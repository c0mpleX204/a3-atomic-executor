"""Plan or run a multi-seed sweep through the A3 visual packing entry point."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from itertools import batched, groupby
import json
from math import isfinite, sqrt
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / 'scripts/run_vulcan_constraints.py'
SCENARIOS = ('missing-columns', 'partial-gaps', 'cross-column', 'tilted', 'prefilled', 'two-boxes')
MODES = ('truth', 'rgbd')
ROLES = ('planner', 'executor', 'evaluator')
PHYSICAL_RESULTS = {'physical_transfer_pass': True, 'physical_transfer_fail': False}
STARTED_RESULTS = {*PHYSICAL_RESULTS, 'runtime_error'}
UPSTREAM_REVISION = 'a61b13f'
LEGACY_BUDGET_MESSAGES = {
    'API request budget exhausted; no automatic retry',
    'Reported API token limit reached; no further request issued',
}


@dataclass(frozen=True)
class Episode:
    scenario: str
    geometry: str
    seed: int

    @property
    def folder(self):
        return Path(self.geometry) / self.scenario / f'seed-{self.seed}'


def make_plan(args):
    return [
        Episode(scenario, mode, seed)
        for mode, count in zip(MODES, (args.truth_episodes, args.rgbd_episodes), strict=True)
        for scenario in args.scenarios
        for seed in range(args.seed_start, args.seed_start + count)
    ]


def episode_command(args, episode, output):
    command = [sys.executable, str(ENTRY), '--sim-root', str(args.sim_root),
               '--scenario', episode.scenario, '--geometry', episode.geometry,
               '--profile', args.profile, '--seed', str(episode.seed), '--output', str(output)]
    if episode.scenario == 'tilted':
        command += ['--tilt-level', args.tilt_level]
    if episode.scenario == 'two-boxes':
        command += ['--box-quota', str(args.box_quota)]
    if args.no_randomize:
        command.append('--no-randomize')
    return command


def run_episode(args, episode, suite):
    output = suite / episode.folder
    report_path = output / 'report.json'
    result = {**asdict(episode), 'report': None, 'returncode': None}
    try:
        run = subprocess.run(episode_command(args, episode, output), cwd=ROOT, check=False)
        result['returncode'] = run.returncode
        report = json.loads(report_path.read_text(encoding='utf-8'))
        result['report'] = report_path.relative_to(suite).as_posix()
        if any(report[key] != value for key, value in asdict(episode).items()):
            raise ValueError('Episode report does not match the scheduled scenario, geometry and seed')
        status = report['status']
        if status not in {*PHYSICAL_RESULTS, 'setup_error', 'runtime_error'}:
            raise ValueError(f'Unexpected episode status {status!r}')
        if report['success'] is not PHYSICAL_RESULTS.get(status):
            raise ValueError('Episode status and success flag disagree')
        if run.returncode != (0 if status == 'physical_transfer_pass' else 2):
            raise ValueError('Child exit code and episode status disagree')
        by_role = report['api_by_role']
        total_usage = {'calls': report['api_calls'], 'wait_seconds': report['api_wall_seconds']}
        for usage in [total_usage, *(by_role[role] for role in ROLES)]:
            calls, wait = usage['calls'], usage['wait_seconds']
            if (type(calls) is not int or calls < 0
                    or type(wait) not in (int, float) or not isfinite(wait) or wait < 0):
                raise ValueError('Episode report has invalid API usage statistics')
        result.update(status=status, success=report['success'], motion_started=report['motion_started'],
                      api_calls=total_usage['calls'], api_wall_seconds=total_usage['wait_seconds'],
                      api_by_role=by_role,
                      stop_error=report.get('stop_error') or report.get('scoring_error'))
        if 'budget_exhaustion' in report:
            result['budget_exhaustion'] = report['budget_exhaustion']
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result.update(status='launcher_error', success=None,
                      stop_error={'type': type(exc).__name__, 'message': str(exc)})
    return result


def previous_results(directory, manifest):
    previous_manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    contract = ('sim_revision', 'profile', 'randomize', 'tilt_level', 'box_quota', 'episodes')
    for key in contract:
        if previous_manifest[key] != manifest[key]:
            raise ValueError(f'Previous suite differs in {key}')
    previous = json.loads((directory / 'summary.json').read_text(encoding='utf-8'))
    if previous['status'] != 'halted' or previous['active_episodes']:
        raise ValueError('Continuation requires a halted suite with no active episodes')
    results = []
    for scheduled, old in zip(manifest['episodes'][:len(previous['episodes'])], previous['episodes'], strict=True):
        if any(old[key] != value for key, value in scheduled.items()):
            raise ValueError('Previous results are not a prefix of this plan')
        row = dict(old)
        if row['report'] is not None:
            original_report = (directory / row['report']).resolve()
            if not original_report.is_file():
                raise ValueError(f'Previous episode report is missing: {original_report}')
            row['report'] = str(original_report)
        error = row.get('stop_error') or {}
        if (row['status'] == 'runtime_error' and error.get('type') == 'APIError'
                and error.get('message') in LEGACY_BUDGET_MESSAGES):
            row.update(original_status='runtime_error', status='physical_transfer_fail', success=False,
                       budget_exhaustion=error, stop_error=None)
        results.append(row)
    return results


def wilson_interval(successes, started):
    if not started:
        return None
    fraction = successes / started
    z = 1.959963984540054
    denominator = 1 + z**2 / started
    center = (fraction + z**2 / (2 * started)) / denominator
    radius = z * sqrt((fraction * (1 - fraction) + z**2 / (4 * started)) / started) / denominator
    return [max(0., center - radius), min(1., center + radius)]


def metrics(planned, results):
    started = sum(row['status'] in STARTED_RESULTS for row in results)
    successes = sum(row['status'] == 'physical_transfer_pass' for row in results)
    stats = {status: sum(row['status'] == status for row in results)
             for status in ('physical_transfer_fail', 'setup_error', 'runtime_error', 'launcher_error')}
    usage = [row['api_by_role'] for row in results if 'api_by_role' in row]
    return {'planned': planned, 'recorded': len(results), 'not_recorded': planned - len(results),
            'started': started, 'succeeded': successes, **stats,
            'budget_exhausted': sum(row['status'] == 'physical_transfer_fail'
                                    and 'budget_exhaustion' in row for row in results),
            'success_rate': successes / started if started else None,
            'wilson_95_interval': wilson_interval(successes, started),
            'api_calls': sum(row.get('api_calls', 0) for row in results),
            'api_wall_seconds': round(sum(row.get('api_wall_seconds', 0) for row in results), 3),
            'api_by_role': {
                role: {'calls': sum(record[role]['calls'] for record in usage),
                       'wait_seconds': round(sum(record[role]['wait_seconds'] for record in usage), 3)}
                for role in ROLES}}


def summarize(plan, results):
    total_by_mode, by_scenario = {}, {}
    for mode in MODES:
        total_by_mode[mode] = metrics(sum(item.geometry == mode for item in plan),
                                      [row for row in results if row['geometry'] == mode])
        # Scene strata can have different success probabilities.
        total_by_mode[mode].pop('wilson_95_interval')
    for scenario in dict.fromkeys(item.scenario for item in plan):
        scene_rows = [row for row in results if row['scenario'] == scenario]
        by_scenario[scenario] = {
            mode: metrics(sum(item.geometry == mode and item.scenario == scenario for item in plan),
                          [row for row in scene_rows if row['geometry'] == mode])
            for mode in MODES}
        finished = {mode: {row['seed']: row['success'] for row in scene_rows
                           if row['geometry'] == mode and row['status'] in PHYSICAL_RESULTS}
                    for mode in MODES}
        by_scenario[scenario]['completed_pairs'] = [
            {'seed': seed, 'truth': finished['truth'][seed], 'rgbd': finished['rgbd'][seed]}
            for seed in sorted(finished['truth'].keys() & finished['rgbd'].keys())]
    return {'by_geometry': total_by_mode, 'by_scenario': by_scenario}


def write_json(path, payload):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + '\n',
                         encoding='utf-8')
    temporary.replace(path)


def run_suite(args, plan, manifest, retained=()):
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'manifest.json', manifest)
    results = list(retained)
    status = 'running'
    active = []
    summary_path = args.output / 'summary.json'
    waves = (wave for _, episodes in groupby(plan[len(results):], key=lambda episode: episode.geometry)
             for wave in batched(episodes, args.workers))
    try:
        for wave in waves:
            active = [asdict(episode) for episode in wave]
            write_json(summary_path, {'status': status, 'active_episodes': active,
                                      **summarize(plan, results), 'episodes': results})
            for number, episode in enumerate(wave, start=len(results) + 1):
                print(f'[{number}/{len(plan)}] {episode.geometry} {episode.scenario} seed {episode.seed}', flush=True)
            if len(wave) == 1:
                completed = [run_episode(args, wave[0], args.output)]
            else:
                # Each worker runs an independent subprocess and records its
                # own outcome, including errors.
                with ThreadPoolExecutor(max_workers=len(wave)) as pool:
                    futures = [pool.submit(run_episode, args, episode, args.output) for episode in wave]
                    completed = [future.result() for future in futures]
            results.extend(completed)
            active = []
        else:
            status = 'complete'
    except KeyboardInterrupt:
        status = 'interrupted'
    write_json(summary_path, {'status': status, 'active_episodes': active,
                              **summarize(plan, results), 'episodes': results})
    print(f'{status}: {summary_path}', flush=True)
    return {'complete': 0, 'interrupted': 130}[status]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='Launch episodes. The default only prints the plan.')
    parser.add_argument('--sim-root', type=Path, default=os.environ.get('A3_SIM_ROOT'),
                        help=f'Upstream source checkout at {UPSTREAM_REVISION}, or set A3_SIM_ROOT')
    parser.add_argument('--scenarios', nargs='+', choices=SCENARIOS, default=SCENARIOS)
    parser.add_argument('--truth-episodes', type=int, default=1, help='Reference episodes per scenario')
    parser.add_argument('--rgbd-episodes', type=int, default=5, help='RGB-D episodes per scenario')
    parser.add_argument('--workers', type=int, default=1, help='Maximum concurrent episode processes')
    parser.add_argument('--seed-start', type=int, default=13000)
    parser.add_argument('--profile', choices=('basic', 'medium', 'advanced'), default='basic')
    parser.add_argument('--tilt-level', choices=('mild', 'fallen'), default='mild')
    parser.add_argument('--box-quota', type=int, choices=(5, 10), default=5)
    parser.add_argument('--no-randomize', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--continue-from', type=Path, help='Reuse saved results from a halted suite with the same plan')
    args = parser.parse_args()

    if min(args.truth_episodes, args.rgbd_episodes, args.seed_start) < 0 or not (args.truth_episodes or args.rgbd_episodes):
        parser.error('Episode counts and seed must be nonnegative, with at least one episode per scenario')
    if len(set(args.scenarios)) != len(args.scenarios):
        parser.error('Choose each scenario at most once')
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.sim_root is None:
        parser.error('Set --sim-root or A3_SIM_ROOT')
    args.sim_root = args.sim_root.resolve()
    if not (args.sim_root / 'src/a3_dual_arm_sim/tasks/cookie_scenarios.py').is_file():
        parser.error('The simulator checkout is missing the scenario source')
    try:
        revision = subprocess.check_output(['git', '-C', str(args.sim_root), 'rev-parse', 'HEAD'],
                                           text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        parser.error('Could not read the Git revision of the simulator checkout')
    if not revision.startswith(UPSTREAM_REVISION):
        parser.error(f'The simulator checkout must be at {UPSTREAM_REVISION}, found {revision}')
    args.output = (args.output or ROOT / 'artifacts/vulcan-constraints' /
                   f'scenario-sweep-{datetime.now():%Y%m%d-%H%M%S-%f}').resolve()
    plan = make_plan(args)
    manifest = {'sim_root': str(args.sim_root), 'sim_revision': revision, 'output': str(args.output),
                'profile': args.profile, 'randomize': not args.no_randomize,
                'tilt_level': args.tilt_level, 'box_quota': args.box_quota,
                'truth_episodes_per_scenario': args.truth_episodes, 'rgbd_episodes_per_scenario': args.rgbd_episodes,
                'workers': args.workers,
                'success_rate_denominator': 'physical pass + physical fail + runtime error',
                'episodes': [asdict(episode) for episode in plan]}
    retained = []
    if args.continue_from is not None:
        source = args.continue_from.resolve()
        try:
            retained = previous_results(source, manifest)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            parser.error(f'Cannot continue from {source}: {exc}')
        manifest.update(continued_from=str(source), retained_episode_count=len(retained))
    if args.run:
        return run_suite(args, plan, manifest, retained)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    sys.exit(main())
