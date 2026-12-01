"""Run the same visual policy with either truth or measured RGB-D geometry."""
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
import subprocess
import sys

import cv2
import numpy as np

from .bailian import APIBudgetExhausted, APIError, BailianClient
from .placement_verification import PlacementUnverified, PlacementVerifier


ORIGINAL_TASK = '把右侧源盒里的饼干搬 20 片到左侧目标盒，两列各 10 片。由你决定每次夹几片、选哪些、放在哪。'


def create_env(args):
    if not args.scenario:
        from a3_dual_arm_sim.tasks.cookie_2x10 import A3Cookie2x10Env, Cookie2x10TaskConfig
        env = A3Cookie2x10Env(action_mode='joint_position', render_cameras=False,
                              task_config=replace(Cookie2x10TaskConfig(), terminate_on_success=False))
        return env, ORIGINAL_TASK, {'randomize_cookies': False, 'randomize_boxes': False}

    from a3_dual_arm_sim.workflows.benchmark import CookieScenarioBenchmark

    randomize = not args.no_randomize
    benchmark = CookieScenarioBenchmark(args.scenario, tilt_level=args.tilt_level, box_quota=args.box_quota,
                                        profile=args.profile, randomize_boxes=randomize, randomize_cookies=randomize)
    # The batch solver already limits all attempted actions, including rewinds.
    # Give the upstream environment the same horizon as the 2x10 baseline.
    benchmark.config = replace(benchmark.config, horizon=6000)
    env = benchmark.create_env(render_cameras=False)
    options = {
        'randomize_cookies': randomize, 'randomize_boxes': randomize,
        'randomize_source_bin': randomize, 'randomize_target_bin': randomize,
        'source_bin_noise_m': benchmark.source_bin_noise_m,
        'target_bin_noise_m': benchmark.target_bin_noise_m,
        'target_bin_yaw_noise_rad': benchmark.target_bin_yaw_noise_rad,
        'randomization_profile': args.profile, 'appearance_seed': args.seed,
        'randomization_settings': benchmark.randomization_settings,
    }
    instruction = (benchmark._episode_task(None, args.seed) +
                   ' In the first image, the large tray on the right contains the source cookies. '
                   'The smaller tray or trays toward the left foreground are the destination.')
    if args.scenario == 'prefilled':
        instruction += ' Keep the five cookies already in the small tray and fill its other strip.'
    return env, instruction, options


def simulator_sources(configured_root):
    import a3_dual_arm_sim

    package = Path(a3_dual_arm_sim.__file__).resolve().parent
    if configured_root and package != Path(configured_root).resolve() / 'src' / 'a3_dual_arm_sim':
        raise ValueError('The configured A3 source checkout did not supply the imported simulator')
    sources = ('tasks/cookie_2x10.py', 'tasks/cookie_transfer.py', 'tasks/cookie_scenarios.py',
               'workflows/benchmark.py', 'config.py', 'sim/env.py')
    hashes = {name: sha256((package / name).read_bytes()).hexdigest()
              for name in sources if (package / name).is_file()}
    revision = None
    try:
        result = subprocess.run(['git', '-C', str(package), 'rev-parse', '--show-toplevel', 'HEAD'],
                                capture_output=True, text=True, timeout=5, check=True)
        root, head = result.stdout.strip().splitlines()
        if Path(root).resolve() == package.parent.parent:
            revision = head
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return {'package': str(package), 'revision': revision, 'source_sha256': hashes}


def implementation_sources():
    root = Path(__file__).resolve().parents[1]
    sources = ('scripts/run_vulcan_constraints.py', 'vulcan_like/packing_evaluation.py',
               'vulcan_like/batch_task.py', 'vulcan_like/packing_rgbd.py',
               'vulcan_like/visual_packing.py', 'vulcan_like/packing.py', 'vulcan_like/placement_verification.py',
               'vulcan_like/batch_constraints.py', 'vulcan_like/constraints.py',
               'vulcan_like/arrangement.py', 'vulcan_like/primitive_tools.py',
               'vulcan_like/bailian.py', 'vulcan_like/agent.py', 'perception/a3_rgbd.py',
               'perception/adaptive_cookie_rgbd.py', 'perception/box_instances.py', 'a3_executor.py')
    return {name: sha256((root / name).read_bytes()).hexdigest() for name in sources}


def api_usage(records):
    roles = {role: {'calls': 0, 'wait_seconds': 0.} for role in ('planner', 'executor', 'evaluator')}
    for record in records:
        role = next(role for role in roles if role in record['role'])
        roles[role]['calls'] += 1
        roles[role]['wait_seconds'] += record.get('wall_seconds', 0.)
    for item in roles.values():
        item['wait_seconds'] = round(item['wait_seconds'], 3)
    return roles


def physical_report(solver, baseline_ids, baseline_sources, before_right, blocked):
    env, task = solver.env, solver.task
    packed = task.packed_by_box()
    added = sorted(set().union(*map(set, packed)) - baseline_ids)
    remaining = sum(env.privileged_cookie_in_source(i) for i in range(len(env._cookie_bodies)))
    right = bool(np.array_equal(before_right, env.last_applied_action[8:]))
    released = bool(added) and not any(any(env.privileged_left_finger_contacts(i)) for i in added)
    columns = task.counts(packed)
    official = task.official_metrics()
    goal_achieved = (official['success'] if task.scenario else
                     columns == (10, 10) and task.hold >= env.task_config.success_hold_steps)
    success = bool(goal_achieved and right and not blocked and released and len(added) == task.goal
                   and remaining == baseline_sources - task.goal)
    return {'success': success, 'scenario_metrics': official or None,
            'target_ids_by_box': packed, 'target_quotas': task.quotas,
            'target_count_before': len(baseline_ids), 'target_count_after': sum(map(len, packed)),
            'added_object_ids': added, 'source_count_before': baseline_sources, 'source_count_after': remaining,
            'target_column_counts': columns, 'required_target_count': task.goal,
            'original_task_stable_ticks': task.hold, 'released': released, 'inactive_arm_unchanged': right,
            'attempted_control_ticks': solver.ticks, 'accepted_sim_seconds': float(env.data.time)}


def run_visual_packing(args, output, render_video, configured_root, *, client_factory=None,
                       allow_repack_backtrack=True):
    output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    placement_verification = getattr(args, 'placement_verification', None)
    if placement_verification is None:
        placement_verification = 'rgbd' if args.geometry == 'rgbd' else 'api'
    report = {'scenario': args.scenario or '2x10', 'geometry': args.geometry, 'seed': args.seed,
              'placement_verification': placement_verification,
              'planner_input': 'current RGB, task, and sanitized recent action history',
              'executor_geometry': ('calibrated RGB-D cookie poses, tray floor/axes and initial occupancy'
                                    if args.geometry == 'rgbd' else 'simulator scene queries'),
              'physics_truth': ('body and fixture association after RGB-D grounding; collision simulation, '
                                'contact/lift/slip/release checks, Evaluator highlights and evidence, official scoring'),
              'limits': {'api_calls': 30, 'reported_tokens': 80000, 'plans': 18, 'control_ticks': 5800},
               'allow_repack_backtrack': allow_repack_backtrack,
              'expert_calls_blocked': [], 'success': None, 'status': 'setup_error', 'stop_error': None}
    env = sensor = geometry_sensor = tools = client = solver = packing = None
    movie = []
    started = perf_counter()
    running = False

    def guard(frame, event, arg):
        if event == 'call' and '/a3_dual_arm_sim/controllers/' in frame.f_code.co_filename.replace('\\', '/'):
            report['expert_calls_blocked'].append(frame.f_code.co_name)
            raise RuntimeError('Expert controller call forbidden')

    def record(tick, phase):
        if tick % 2 == 0:
            movie.append((env.data.qpos.copy(), f'{packing.selected_label} | {phase}'))

    try:
        report['source_sha256'] = implementation_sources()
        report['simulator'] = simulator_sources(configured_root)
        from perception.a3_rgbd import A3RGBDSensor

        from .batch_constraints import BatchSolver
        from .packing_rgbd import RGBDPackingGeometry
        from .primitive_tools import PrimitiveTools
        from .visual_packing import VisualPacking, VisualPackingRoles

        env, default_instruction, options = create_env(args)
        instruction = args.instruction if args.instruction is not None else default_instruction
        report.update(instruction=instruction, reset_options=options, horizon=env.config.horizon)
        env.reset(seed=args.seed, options=options)
        report['scenario_initialization'] = getattr(env, 'scenario_metadata', None)
        sensor = A3RGBDSensor(env.model, env.data, width=640, height=480)
        tools = PrimitiveTools(env, sensor, lambda *_: None)
        solver = BatchSolver(tools, record)
        baseline_ids = set(solver.packed())
        baseline_sources = sum(env.privileged_cookie_in_source(i) for i in range(len(env._cookie_bodies)))
        before_right = env.last_applied_action[8:].copy()
        geometry = None
        capture_geometry = None
        placement_verifier = None
        if args.geometry == 'rgbd':
            task = solver.task
            config = env.config.cookie_transfer
            geometry = RGBDPackingGeometry(size=2 * env.COOKIE_HALF_SIZE,
                                           outer_size=2 * np.asarray(config.target_bin_half_size_m),
                                           wall_thickness_m=config.bin_wall_thickness_m,
                                           xs=task.xs, ys=task.ys, quotas=task.quotas)
            geometry_sensor = A3RGBDSensor(env.model, env.data, width=1600, height=1200)
            capture_geometry = geometry_sensor.capture
            report['rgbd_source_image_size'] = [1600, 1200]
            if placement_verification == 'rgbd':
                placement_verifier = PlacementVerifier(
                    capture_geometry, lambda frames: geometry.observe_targets(frames, env.TARGET_SLOT_TOLERANCE),
                    columns=task.columns, quotas=task.quotas,
                    count_only=task.scenario == 'two-boxes' and task.quotas == (5, 5))
        packing = VisualPacking(VisualPackingRoles(None, instruction), solver, movie, output,
                                geometry=geometry, capture_geometry=capture_geometry,
                                placement_verifier=placement_verifier)
        report['initial_row_claims'] = [sorted(rows) for rows in packing.row_claims]
        if geometry is not None:
            report['measured_trays'] = [{'floor_m': tray.floor.tolist(), 'axes_world': tray.axes.tolist()}
                                        for tray in geometry.trays]
        if args.preflight:
            report['status'] = 'preflight_ready'
        else:
            factory = BailianClient.from_env if client_factory is None else client_factory
            client = factory(max_calls=30, max_reported_tokens=80000)
            packing.roles.client = client
            report['model'] = client.model
            movie.append((env.data.qpos.copy(), 'initial'))
            running = True
            sys.setprofile(guard)
            try:
                report['selected_object'] = packing.run(allow_repack_backtrack=allow_repack_backtrack)
            finally:
                sys.setprofile(None)
            report['plan_limit_reached'] = packing.plan_limit_reached
    except APIBudgetExhausted as exc:
        report.update(status='physical_transfer_fail', success=False,
                      budget_exhaustion={'type': type(exc).__name__, 'message': str(exc)})
    except PlacementUnverified as exc:
        report.update(status='placement_unverified' if running else 'setup_error', success=False,
                      stop_error={'type': type(exc).__name__, 'message': str(exc)})
    except Exception as exc:
        report['status'] = 'runtime_error' if running else 'setup_error'
        message = str(exc)
        if client is not None:
            message = message.replace(client.api_key, '[redacted]').replace(client.base_url, '[redacted]')
        if isinstance(exc, APIError) and client is not None and message.startswith(
                f'{getattr(client, "provider_name", "Bailian")} HTTP '):
            message = ' '.join(message.split()[:3])
        report['stop_error'] = {'type': type(exc).__name__, 'message': message}

    try:
        if solver is not None:
            try:
                physical = physical_report(solver, baseline_ids, baseline_sources, before_right,
                                           report['expert_calls_blocked'])
                verified = physical.pop('success')
                report.update(physical)
                report['physical_success'] = verified
                if running and report['stop_error'] is None and 'budget_exhaustion' not in report:
                    report.update(success=verified, status='physical_transfer_pass' if verified else 'physical_transfer_fail')
            except Exception as exc:
                report['scoring_error'] = {'type': type(exc).__name__, 'message': str(exc)}
                report.update(status='runtime_error' if running else 'setup_error', success=None)
            if movie:
                movie.append((env.data.qpos.copy(), report['status']))
            if report['stop_error'] is not None or 'scoring_error' in report or 'budget_exhaustion' in report:
                try:
                    state, action, steps, hold = solver.checkpoint()[:4]
                    np.savez_compressed(output / 'stopped-state.npz', state=state, action=action,
                                        env_steps=steps, success_hold_count=hold, official_hold_count=solver.task.hold)
                except (OSError, RuntimeError, ValueError) as exc:
                    report['snapshot_error'] = {'type': type(exc).__name__, 'message': str(exc)}
        report['motion_started'] = bool(solver and solver.ticks)
        report['wall_seconds_before_video'] = round(perf_counter() - started, 3)
        if movie:
            try:
                report['video_frames'] = render_video(env, movie, output / 'preview.mp4')
            except Exception as exc:
                report['video_error'] = str(exc)
        records = client.records if client else []
        report.update(api_by_role=api_usage(records), api_calls=len(records),
                      api_wall_seconds=round(sum(r.get('wall_seconds', 0.) for r in records), 3),
                      reported_tokens=sum(r.get('usage', {}).get('total_tokens', 0) for r in records),
                      wall_seconds_with_video=round(perf_counter() - started, 3))
        for name, value in (('api-usage.json', records), ('report.json', report)):
            (output / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                                       encoding='utf-8')
    finally:
        for resource in (tools, geometry_sensor, sensor, env):
            if resource is not None:
                resource.close()
    print(f'{report["status"]}: {output.resolve()}', flush=True)
    return 0 if report['status'] in ('preflight_ready', 'physical_transfer_pass') else 2
