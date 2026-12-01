"""Run the object-agnostic RGB-D box tool on an archived A3 checkpoint."""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import sys
from time import perf_counter
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--sim-root', type=Path, required=True)
    parser.add_argument('--scenario', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--checkpoint', required=True, help='Use initial, packing-03.npz, or stopped-state.npz')
    parser.add_argument('--camera', action='append', choices=('front', 'left_wrist', 'right_wrist'),
                        help='Repeat to choose views. The default uses all three.')
    parser.add_argument('--score-sim', action='store_true', help='Compare tool output against simulated object IDs')
    parser.add_argument('--source-strip-offset-m', type=float,
                        help='Measure one source strip at this x offset from the source tray center')
    parser.add_argument('--strip-width-m', type=float, help='Width of the selected source strip')
    parser.add_argument('--group', type=int, nargs='+', help='IDs of consecutive pieces to mark as a group')
    parser.add_argument('--overlays', type=Path, help='Save the RGB projections to this new directory')
    parser.add_argument('--resolution', type=int, nargs=2, default=(1600, 1200), metavar=('WIDTH', 'HEIGHT'))
    args = parser.parse_args()
    if args.source_strip_offset_m is not None and (not args.strip_width_m or args.strip_width_m <= 0):
        parser.error('--source-strip-offset-m requires a positive --strip-width-m')
    if args.source_strip_offset_m is None and (args.group is not None or args.overlays is not None):
        parser.error('--group and --overlays require --source-strip-offset-m')
    sys.path[:0] = [str(args.sim_root.resolve() / 'src'), str(ROOT)]

    import cv2
    import numpy as np
    from PIL import Image
    from scipy.optimize import linear_sum_assignment

    from perception.a3_rgbd import A3RGBDSensor, backproject_world
    from perception.box_instances import BoxInterior, attach_group_center, draw_strip_instances, measure_box_instances
    from vulcan_like.batch_constraints import BatchSolver
    from vulcan_like.packing_evaluation import create_env
    from vulcan_like.packing_rgbd import tray_proposals
    from vulcan_like.primitive_tools import PrimitiveTools

    cv2.setNumThreads(1)
    prefix = f'episodes/rgbd/{args.scenario}/seed-{args.seed}'
    with zipfile.ZipFile(args.archive) as archive:
        report = json.loads(archive.read(f'{prefix}/report.json'))
        checkpoint = None if args.checkpoint == 'initial' else archive.read(f'{prefix}/{args.checkpoint}')
    scene = report['scenario_initialization']
    args.profile = report['reset_options']['randomization_profile']
    args.no_randomize = not report['reset_options']['randomize_cookies']
    args.tilt_level = scene.get('tilt_level') if args.scenario == 'tilted' else None
    args.box_quota = report['target_quotas'][0] if args.scenario == 'two-boxes' else None
    env, _, _ = create_env(args)
    results = []
    try:
        env.reset(seed=args.seed, options=report['reset_options'])
        with A3RGBDSensor(env.model, env.data, width=640, height=480) as low, \
                A3RGBDSensor(env.model, env.data, width=args.resolution[0], height=args.resolution[1]) as detail:
            tools = PrimitiveTools(env, low, lambda *_: None)
            try:
                solver = BatchSolver(tools, lambda *_: None)
                initial = low.capture()
                scene_config = env.config.cookie_transfer
                is_source = args.source_strip_offset_m is not None
                half_size = np.asarray(scene_config.source_bin_half_size_m if is_source
                                       else scene_config.target_bin_half_size_m)
                outer = 2 * half_size
                trays = sorted(tray_proposals(initial, backproject_world(initial), outer),
                               key=lambda tray: -tray.floor[0])
                expected = 1 if is_source else len(report['target_quotas'])
                if len(trays) != expected:
                    raise RuntimeError(f'RGB-D detected {len(trays)} boxes of the requested size, expected {expected}')
                if checkpoint is not None:
                    with np.load(io.BytesIO(checkpoint)) as state:
                        hold = next(key for key in ('scenario_hold_count', 'official_hold_count',
                                                    'success_hold_count') if key in state.files)
                        solver.restore((state['state'], state['action'], int(state['env_steps']),
                                        int(state['success_hold_count']), int(state[hold])))
                cameras = args.camera or ('front', 'left_wrist', 'right_wrist')
                frames = tuple(detail.capture(name) for name in cameras)
                for index, tray in enumerate(trays):
                    if is_source:
                        origin = tray.floor + args.source_strip_offset_m * tray.axes[:, 0]
                        extent = [args.strip_width_m / 2, half_size[1] - scene_config.bin_wall_thickness_m - .001]
                        box = BoxInterior(origin, tray.axes, np.array(extent), .08)
                    else:
                        box = BoxInterior(tray.floor, tray.axes, env.TARGET_INNER_HALF_SIZE - .0005, .08)
                    started = perf_counter()
                    result = {'box': index, **measure_box_instances(frames, box, ordered_strip=is_source)}
                    result['compute_ms'] = (perf_counter() - started) * 1000
                    group = attach_group_center(result, box, args.group) if args.group else None
                    if args.group:
                        result['group'] = group
                    if args.overlays is not None:
                        args.overlays.mkdir(parents=True, exist_ok=False)
                        for frame in frames:
                            image = draw_strip_instances(frame, box, result, group)
                            Image.fromarray(image).save(args.overlays / f'{frame.camera_id}.png')
                    if args.score_sim:
                        if is_source:
                            source_ids = [i for i in range(len(env._cookie_bodies))
                                          if env.privileged_cookie_in_source(i)]
                            positions = env.data.xpos[[env._cookie_bodies[i] for i in source_ids]]
                            local = (positions - box.floor) @ box.axes
                            ids = [i for i, position in zip(source_ids, local, strict=True)
                                   if np.all(np.abs(position[:2]) <= box.half_size_m)]
                        else:
                            ids = solver.task.packed_by_box()[index]
                        body_ids = [env._cookie_bodies[item] for item in ids]
                        actual = env.data.xpos[body_ids, :2]
                        visible = np.array([x['visible_center_world_m'][:2] for x in result['instances']])
                        errors = []
                        if len(actual) and len(visible):
                            distances = np.linalg.norm(visible[:, None] - actual, axis=2)
                            i, j = linear_sum_assignment(distances)
                            errors = (1000 * distances[i, j]).tolist()
                        result['simulation_comparison'] = {'count': len(ids), 'matched_xy_errors_mm': errors}
                    results.append(result)
            finally:
                tools.close()
    finally:
        env.close()
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
