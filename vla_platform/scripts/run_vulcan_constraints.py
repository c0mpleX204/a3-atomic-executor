"""Run constraint-driven VULCAN-style manipulation in the A3 simulator."""
from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def render_video(env, frames, path, *, title='A3 | Qwen + geometric constraints'):
    import av
    import cv2
    import mujoco as mj
    import numpy as np
    from PIL import Image

    data = mj.MjData(env.model)
    detail = mj.MjvCamera()
    detail.type = mj.mjtCamera.mjCAMERA_FREE
    detail.distance, detail.azimuth, detail.elevation = .31, 135, -32
    site = env._eef_sites[0]
    with mj.Renderer(env.model, height=480, width=640) as renderer, av.open(str(path), mode='w') as file:
        stream = file.add_stream('libx264', rate=10)
        stream.width, stream.height, stream.pix_fmt = 1280, 528, 'yuv420p'
        stream.options = {'crf': '19', 'preset': 'veryfast'}
        for number, (state, phase) in enumerate(frames):
            # Play the accepted physical trajectory in a separate rendering
            # state. Rejected branches remain recorded in events.json.
            data.qpos[:] = state
            mj.mj_forward(env.model, data)
            renderer.update_scene(data, camera='front')
            front = renderer.render().copy()
            detail.lookat[:] = data.site_xpos[site] + [0, 0, -.04]
            renderer.update_scene(data, camera=detail)
            frame = np.zeros((528, 1280, 3), np.uint8)
            frame[48:, :640], frame[48:, 640:] = front, renderer.render()
            cv2.putText(frame, f'{title} | {phase} | {number / 10:.1f} s',
                        (12, 30), cv2.FONT_HERSHEY_SIMPLEX, .63, (255, 220, 0), 1)
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format='rgb24')):
                file.mux(packet)
            if number in (0, len(frames) - 1):
                Image.fromarray(frame).save(path.parent / ('video-first.png' if number == 0 else 'video-final.png'))
        for packet in stream.encode(None):
            file.mux(packet)
    with av.open(str(path)) as file:
        decoded = sum(1 for _ in file.decode(video=0))
    if decoded != len(frames):
        raise RuntimeError('Video does not decode to the recorded frame count')
    return decoded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--seed', type=int, default=11)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--pack-20', action='store_true', help='Run A3 2x10 with a simulator inventory for the Planner')
    mode.add_argument('--visual-pack-20', action='store_true', help='Run A3 2x10 with an image-only scene input to the Planner')
    mode.add_argument('--scenario', choices=('missing-columns', 'partial-gaps', 'cross-column',
                                            'tilted', 'prefilled', 'two-boxes'),
                      help='Run the visual policy on an upstream A3 benchmark scenario')
    parser.add_argument('--sim-root', type=Path, help='A3 simulator source checkout (or set A3_SIM_ROOT)')
    parser.add_argument('--geometry', choices=('truth', 'rgbd'), default='truth', help='Visual Executor geometry source')
    parser.add_argument('--provider', choices=('bailian', 'siliconflow'), default='bailian',
                        help='Model API for visual packing')
    parser.add_argument('--placement-verification', choices=('api', 'rgbd'),
                        help='Use the API baseline or local harness (default for RGB-D geometry)')
    parser.add_argument('--preflight', action='store_true', help='Reset and initialize without remote calls or motion')
    parser.add_argument('--profile', choices=('basic', 'medium', 'advanced'), default='basic')
    parser.add_argument('--no-randomize', action='store_true', help='Disable additional scenario randomization')
    parser.add_argument('--tilt-level', choices=('mild', 'fallen'))
    parser.add_argument('--box-quota', type=int, choices=(5, 10))
    parser.add_argument('--resume-pack', type=Path, help='Resume a verified packing checkpoint from this scene and seed')
    parser.add_argument('--instruction')
    args = parser.parse_args()
    if args.resume_pack and not args.pack_20:
        parser.error('--resume-pack requires --pack-20')
    if args.tilt_level and args.scenario != 'tilted':
        parser.error('--tilt-level requires --scenario tilted')
    if args.box_quota and args.scenario != 'two-boxes':
        parser.error('--box-quota requires --scenario two-boxes')
    if args.placement_verification == 'rgbd' and (
            args.geometry != 'rgbd' or not (args.visual_pack_20 or args.scenario)):
        parser.error('--placement-verification rgbd requires a visual packing mode with --geometry rgbd')
    output = args.output or ROOT / 'artifacts/vulcan-constraints' / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    configured_root = args.sim_root or os.environ.get('A3_SIM_ROOT')
    if configured_root:
        sys.path.insert(0, str(Path(configured_root).resolve() / 'src'))
    elif not args.scenario:
        sys.path.insert(0, str(ROOT / 'third_party/a3_local_sim/src'))
    if args.visual_pack_20 or args.scenario:
        from vulcan_like.bailian import BailianClient
        from vulcan_like.packing_evaluation import run_visual_packing
        factory = BailianClient.from_siliconflow_keyfile if args.provider == 'siliconflow' else None
        return run_visual_packing(args, output, render_video, configured_root, client_factory=factory)
    if args.provider == 'siliconflow':
        parser.error('--provider siliconflow requires --visual-pack-20 or --scenario')
    if args.geometry != 'truth' or args.preflight:
        parser.error('--geometry rgbd and --preflight require --visual-pack-20 or --scenario')
    return run_legacy(args, output)


def run_legacy(args, output):
    import cv2
    import numpy as np
    from a3_dual_arm_sim.tasks.cookie_2x10 import A3Cookie2x10Env
    from perception.a3_rgbd import A3RGBDSensor
    from vulcan_like.arrangement import Arrangement, ModelRoles, write_json
    from vulcan_like.bailian import APIError, BailianClient
    from vulcan_like.constraints import ConstraintSolver
    from vulcan_like.primitive_tools import PrimitiveTools

    pack_twenty = args.pack_20
    if args.instruction is None:
        args.instruction = ('把右侧源盒里的饼干搬 20 片到左侧目标盒，两列各 10 片。由你决定每次夹几片、选哪些、放在哪。'
                            if pack_twenty else '从右侧大托盘取一片饼干，放到左侧小盒子内，松开夹爪并撤回。只搬一片。')
    cv2.setNumThreads(1)
    client = BailianClient.from_env()
    client.max_calls, client.max_reported_tokens = (30, 80_000) if pack_twenty else (24, 50_000)
    output.mkdir(parents=True, exist_ok=False)
    if pack_twenty:
        from dataclasses import replace
        from a3_dual_arm_sim.tasks.cookie_2x10 import Cookie2x10TaskConfig
        from vulcan_like.batch_constraints import BatchSolver
        from vulcan_like.packing import Packing, PackingRoles
        env = A3Cookie2x10Env(action_mode='joint_position',render_cameras=False,
                              task_config=replace(Cookie2x10TaskConfig(),terminate_on_success=False))
    else:
        env = A3Cookie2x10Env(action_mode='joint_position', render_cameras=False)
    sensor, tools = None, None
    blocked_calls = []
    report = {'model': client.model, 'seed': args.seed, 'instruction': args.instruction,
              'scope': ('Original 20-cookie A3 MuJoCo packing task with simulator geometry queries' if pack_twenty
                        else 'Single-cookie transfer in an A3 MuJoCo scene with simulator geometry queries'),
              'expert_calls_blocked': blocked_calls, 'status': 'failed'}

    def guard(frame, event, arg):
        if event == 'call' and '/a3_dual_arm_sim/controllers/' in frame.f_code.co_filename.replace('\\', '/'):
            blocked_calls.append(frame.f_code.co_name)
            raise RuntimeError('Expert controller call forbidden')

    def record(tick, phase):
        if tick % 2 == 0:
            label = f'{packing.selected_label} | {phase}' if packing else phase
            movie.append((env.data.qpos.copy(), label))

    movie = []
    packing, solver = None, None
    baseline_target, baseline_sources, before_right = [], None, None
    selected = None
    started = perf_counter()
    sys.setprofile(guard)
    try:
        env.reset(seed=args.seed, options={'randomize_cookies': False, 'randomize_boxes': False})
        sensor = A3RGBDSensor(env.model, env.data, width=640, height=480)
        tools = PrimitiveTools(env, sensor, lambda *_: None)
        solver = BatchSolver(tools, record) if pack_twenty else ConstraintSolver(tools, record)
        baseline_target = [i for i in range(len(env._cookie_bodies)) if env.privileged_cookie_in_target(i)]
        baseline_sources = sum(env.privileged_cookie_in_source(i) for i in range(len(env._cookie_bodies)))
        before_right = env.last_applied_action[8:].copy()
        if pack_twenty:
            packing = Packing(PackingRoles(client, args.instruction), solver, movie, output)
            previous = []
            if args.resume_pack:
                import json
                previous_run = args.resume_pack.parent
                turn = int(args.resume_pack.stem.removeprefix('packing-'))
                entries = json.loads((previous_run / 'events.json').read_text(encoding='utf-8'))
                verified = [e for e in entries if e['kind'] == 'batch_accepted' and e['turn'] <= turn]
                with np.load(args.resume_pack,allow_pickle=False) as data:
                    solver.restore((data['state'],data['action'],int(data['env_steps']),int(data['success_hold_count'])))
                    if 'rows_0' in data:
                        packing.row_claims = tuple(frozenset(map(int,data[f'rows_{i}'])) for i in (0,1))
                    else:
                        packing.row_claims = tuple(frozenset(row for e in verified if e['proof']['column'] == i
                                                           for row in e['proof']['planned_rows']) for i in (0,1))
                packed_ids = set(solver.packed())
                mask = tuple(i in packed_ids for i in range(len(env._cookie_bodies)))
                columns = env.target_column_counts(mask)
                if columns != tuple(map(len,packing.row_claims)):
                    raise ValueError('Checkpoint row allocation does not match physical column counts')
                previous = [{'accepted':e['proof']} for e in verified[-3:]]
                previous.append({'resume':True,'note':'Earlier adjacent insertion lacked enough jaw clearance. '
                                 'Updated solver searches positions within the requested row span, including offsets toward tray ends.'})
                report['resumed_from'] = str(args.resume_pack.resolve())
                report['resume_target_count'] = len(solver.packed())
            movie.append((env.data.qpos.copy(),f'resume: {len(solver.packed())}/20' if args.resume_pack else 'initial'))
            selected = packing.run(recent=previous)
        else:
            movie.append((env.data.qpos.copy(), 'initial'))
            selected = Arrangement(ModelRoles(client,args.instruction),solver,movie,output).run()
    except (APIError, RuntimeError, ValueError) as exc:
        report['error'] = str(exc)
    finally:
        sys.setprofile(None)
    if solver is not None and baseline_sources is not None:
        mask = tuple(env.privileged_cookie_in_target(i) for i in range(len(env._cookie_bodies)))
        target = [i for i,inside in enumerate(mask) if inside]
        added = sorted(set(target) - set(baseline_target))
        remaining = sum(env.privileged_cookie_in_source(i) for i in range(len(env._cookie_bodies)))
        right_unchanged = bool(np.array_equal(before_right, env.last_applied_action[8:]))
        expected = 20 if pack_twenty else 1
        released = bool(added) and not any(any(env.privileged_left_finger_contacts(i)) for i in added)
        columns = env.target_column_counts(mask)
        success = bool(len(added) == expected and released and remaining == baseline_sources - expected
                       and right_unchanged and not blocked_calls and
                       ((columns == (10,10) and env.success_hold_count >= env.task_config.success_hold_steps)
                        if pack_twenty else selected and added == [solver.item(selected)[1]]))
        report.update(status='physical_transfer_pass' if success else 'physical_transfer_fail',
                      selected_object=selected, target_count_before=len(baseline_target), target_count_after=len(target),
                      added_object_ids=added, source_count_before=baseline_sources, source_count_after=remaining,
                      target_column_counts=columns, required_target_count=expected,
                      original_task_stable_ticks=env.success_hold_count,
                      released=released, inactive_arm_unchanged=right_unchanged, attempted_control_ticks=solver.ticks,
                      accepted_sim_seconds=float(env.data.time))
        movie.append((env.data.qpos.copy(), 'verified release' if success else 'last accepted state'))
    report['wall_seconds_before_video'] = round(perf_counter() - started, 3)
    try:
        if movie:
            try:
                report['video_frames'] = render_video(env, movie, output / 'preview.mp4')
            except (RuntimeError, OSError) as exc:
                report['video_error'] = str(exc)
        write_json(output / 'api-usage.json', client.records)
        report['api_calls'] = client.calls
        report['reported_tokens'] = sum(r.get('usage', {}).get('total_tokens', 0) for r in client.records)
        report['api_wall_seconds'] = round(sum(r.get('wall_seconds', 0) for r in client.records), 3)
        report['wall_seconds_with_video'] = round(perf_counter() - started, 3)
        write_json(output / 'report.json', report)
    finally:
        if tools:
            tools.close()
        if sensor:
            sensor.close()
        env.close()
        print(f'{report["status"]}: {output.resolve()}', flush=True)
    return 0 if report['status'] == 'physical_transfer_pass' and 'video_frames' in report else 2


if __name__ == '__main__':
    sys.exit(main())
