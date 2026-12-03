"""Paired joint-endpoint benchmark through the normal guarded planning and baseline CLIs."""
import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import math
from pathlib import Path
from statistics import median

import numpy as np

from ffgd_verify_multimodal import ROOT, invoke_cli, metrics, read_json, sha256, write_json


METHODS = {
    'bare': ('plan', 'LEARNED_PRIOR_WITHOUT_GUIDANCE'),
    'quintic': ('benchmark', 'C_NONLEARNED'),
    'post': ('benchmark', 'D_POST_OPTIMIZATION'),
    'guided': ('plan', 'GUIDED_DIFFUSION'),
}
CAP_COUNTERS = {
    'energy_evaluations': 'completed_energy_evaluations',
    'gradient_evaluations': 'full_energy_gradients',
    'local_metric_refreshes': 'local_metric_refreshes',
}


def checked_sha(path, expected):
    digest = sha256(path)
    if digest != expected:
        raise ValueError(f'Input hash mismatch for {path}')
    return digest


def source_digest(root=ROOT):
    digest = hashlib.sha256()
    for path in sorted((root / 'ffgd').rglob('*.py')):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def run_stage(output, task_path, experiment, method, seeds, source, *, invoke=invoke_cli, require_full_updates=True):
    command, identity = METHODS[method]
    config_path = output.parent.parent / f'{method}_plan.json'
    if command == 'benchmark':
        declared = dict(method=identity, task=str(task_path), planning_config=str(config_path),
                        physical_budget=experiment['physical_budget'], parameter_basis=experiment['parameter_basis'],
                        optimizer_coordinate_scale=experiment['optimizer_coordinate_scale'])
        config_path = output / f'{method}_benchmark.json'
        if config_path.is_file():
            if read_json(config_path) != declared:
                raise ValueError(f'Existing benchmark declaration differs: {config_path}')
        else:
            write_json(config_path, declared)
    receipt_path = output / f'{method}_receipt.json'
    if receipt_path.exists():
        receipt = read_json(receipt_path)
    else:
        print(f'{output.name} {method}: start', flush=True)
        extra = ('--task', task_path) if command == 'plan' else ()
        for attempt in (1, 2):
            name = f'{method}_attempt_{attempt}'
            attempt_path = output / f'{name}.json'
            if attempt_path.exists():
                receipt = read_json(attempt_path)
            else:
                receipt = invoke(output, name, command, '--config', config_path, *extra)
                write_json(attempt_path, receipt)
            # A native Windows access violation has no physics verdict. Retry
            # once with exactly the same inputs and keep both process records.
            if receipt['run'] is not None or receipt['exit_code'] & 0xffffffff != 0xc0000005:
                break
            print(f'{output.name} {method}: native process aborted on attempt {attempt}', flush=True)
    if receipt['run'] is None:
        raise RuntimeError(f'CLI did not finish (exit {receipt["exit_code"]}): {output / method}')
    run = Path(receipt['run'])
    unit = read_json(run / 'manifest.json')
    manifest = read_json(run / 'planning_manifest.json')
    outcome = read_json(run / 'planning_result.json')
    sentinel = read_json(run / 'architecture_sentinel.json')
    if (unit['source_hash'] != source or manifest['method'] != identity or
        sentinel['forbidden_calls'] or not sentinel['file_audit_enforced'] or
        sentinel['call_audit_backend'] != experiment['call_audit_backend'] or
        [row['seed'] for row in outcome['records']] != seeds or
        outcome['requested_candidates'] != len(seeds)):
        raise ValueError(f'Run identity, audit, or denominator mismatch: {run}')
    if read_json(run / 'submitted_problem.json') != read_json(task_path):
        raise ValueError(f'Public task differs in {run}')
    records = []
    duration = read_json(task_path)['task']['duration']
    for row in outcome['records']:
        counters = row.get('query_counters', {})
        for cap, counter in CAP_COUNTERS.items():
            if counters.get(counter, 0) > experiment['physical_budget'][cap]:
                raise ValueError(f'{method} exceeded {cap}: {run}')
        if row['status'] not in ('PLAN_VALID', 'REJECTED', 'INCOMPLETE_VALIDATION', 'INCOMPLETE_BUDGET', 'NOT_RUN_BUDGET_EXHAUSTED'):
            numerical_failure = row.get('error', '').split(':', 1)[0]
            if row['status'] != 'FAILED_NUMERICAL' or numerical_failure not in ('NONFINITE_GUIDANCE', 'NONFINITE_SAMPLE', 'SO3_PI_NONDIFFERENTIABLE'):
                raise ValueError(f'{method} did not return a numerical verdict: {run}, {row}')
        expected_network = 0 if method == 'quintic' else manifest['budget']['sampling']['steps']
        if row.get('validated') and (not row['validation']['input_unchanged'] or row['observed_network_calls'] != expected_network):
            raise ValueError(f'Validator or network evidence mismatch: {run}')
        if row.get('validated') and method != 'bare' and require_full_updates:
            if any(counters.get(CAP_COUNTERS[cap]) != experiment['physical_budget'][cap]
                   for cap in ('gradient_evaluations', 'local_metric_refreshes')):
                raise ValueError(f'Incomplete physical updates for a validated candidate: {run}')
        records.append(dict(
            metrics(row, duration), query_counters=counters, initializer=row.get('initializer'),
            ddim_noise_levels=row.get('ddim_noise_levels'), pose_errors=row.get('validation', {}).get('task_errors', []),
            error=row.get('error'), observed_validator_status=row.get('validation', {}).get('status'),
            validation_elapsed_seconds=row.get('validation_elapsed_seconds'),
            validation_native_propagation_mass_calls=row.get('validation', {}).get('native_propagation_mass_calls'),
            validation_native_actuation_mass_calls=row.get('validation', {}).get('native_actuation_mass_calls'),
            validation_native_geometry_calls=row.get('validation', {}).get('native_geometry_distance_queries'),
        ))
    if not receipt_path.is_file():
        write_json(receipt_path, receipt)
    print(f'{output.name} {method}: {outcome["valid"]}/{len(seeds)} in {unit["wall_seconds"]:.2f}s', flush=True)
    return dict(run=str(run), records=records, selection=outcome['selected_index'],
                unit_wall_seconds=unit['wall_seconds'], planning_wall_seconds=outcome['wall_seconds'])


def check_pair(stages, experiment):
    manifests = {method: read_json(Path(stage['run']) / 'planning_manifest.json')
                 for method, stage in stages.items()}
    guided = manifests['guided']
    shared_fields = ('robot_model_hash', 'robot_physical_hash', 'scene_hash', 'initial_state_hash',
                     'geometry_policy_hash', 'profile', 'parameter_basis', 'guide_grid_points',
                     'guide_collision_grid_points', 'guide_weights', 'task_objective', 'collision_aggregation',
                     'joint_peak_penalty', 'planning_margins', 'physics_backend')
    for method, manifest in manifests.items():
        if any(manifest[key] != guided[key] for key in shared_fields):
            raise ValueError(f'Physical problem or optimizer differs for {method}')
        budget = deepcopy(guided['budget'])
        if method == 'bare':
            budget['sampling'].update(guide_steps=0, local_metric='none', task_metric=False)
        if manifest['budget'] != budget:
            raise ValueError(f'Candidate, timing, or physical budget differs for {method}')
        if method in ('quintic', 'post') and (
            manifest['physical_budget'] != experiment['physical_budget'] or
            manifest['optimizer_coordinate_scale'] != experiment['optimizer_coordinate_scale']
        ):
            raise ValueError(f'Optimizer contract differs for {method}')
        if method != 'quintic' and manifest['checkpoint']['sha256'] != experiment['checkpoint_sha256']:
            raise ValueError(f'Checkpoint differs for {method}')
        if method == 'quintic' and (manifest['learned_network_used'] or manifest['checkpoint']):
            raise ValueError('Quintic baseline used the network')
    for guided_row, post_row, bare_row in zip(*(stages[name]['records'] for name in ('guided', 'post', 'bare'))):
        if guided_row['ddim_noise_levels'] is not None and (
            guided_row['nonfinal_guided_steps'] is None or
            guided_row['repair_calls'] != 0
        ):
            raise ValueError('Guided candidate lacks in-step architecture evidence')
        fields = ('initial_noise_hash', 'ddim_noise_levels')
        for field in fields:
            observed = {tuple(row[field]) if field == 'ddim_noise_levels' else row[field]
                        for row in (guided_row, post_row, bare_row) if row[field] is not None}
            if len(observed) > 1:
                raise ValueError(f'Sampling pairing differs for {field}')
        index = post_row['candidate_index']
        post_initial = Path(stages['post']['run']) / f'candidate_{index:03d}' / 'initial_free.npy'
        bare_candidate = Path(stages['bare']['run']) / f'candidate_{index:03d}' / 'candidate.npz'
        if post_initial.exists() and bare_candidate.exists():
            with np.load(bare_candidate, allow_pickle=False) as saved:
                if not np.array_equal(np.load(post_initial, allow_pickle=False), saved['free']):
                    raise ValueError('Post-optimization did not start from the identical bare diffusion output')


def distribution(values):
    numbers = [value for value in values if value is not None]
    if not numbers:
        return None
    return dict(n=len(numbers), minimum=min(numbers), median=median(numbers), maximum=max(numbers))


def summarize(tasks):
    summary = {}
    for method in METHODS:
        stages = [task['stages'][method] for task in tasks]
        records = [row for stage in stages for row in stage['records']]
        passed = [row for row in records if row['status'] == 'PLAN_VALID']
        keys = ('terminal_position_mm', 'terminal_rotation_deg', 'wall_seconds', 'clearance_m', 'torque_ratio')
        summary[method] = dict(
            candidate_passes=len(passed), candidates=len(records), tasks_passed=sum(stage['selection'] is not None for stage in stages),
            tasks=len(stages), failure_statuses=dict(Counter(row['status'] for row in records if row['status'] != 'PLAN_VALID')),
            all_results={key: distribution(row[key] for row in records) for key in keys},
            passed_pose={key: distribution(row[key] for row in passed) for key in keys[:2]},
            unit_wall_seconds=distribution(stage['unit_wall_seconds'] for stage in stages),
            planning_wall_seconds=distribution(stage['planning_wall_seconds'] for stage in stages),
            physical_calls={key: distribution(row['query_counters'].get(key) for row in records) for key in CAP_COUNTERS.values()},
            first_pass_seconds=distribution(min(
                (row['validation_elapsed_seconds'] for row in stage['records'] if row['status'] == 'PLAN_VALID'),
                default=None) for stage in stages),
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--holdout', type=Path, help='explicit frozen public test manifest')
    args = parser.parse_args()
    experiment = read_json(args.config)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    planning_path = ROOT / experiment['planning_config']
    planning = read_json(planning_path)
    planning['checkpoint'] = str((ROOT / experiment['checkpoint']).resolve())
    planning['profile'] = str((ROOT / planning['profile']).resolve())
    planning['call_audit_backend'] = experiment['call_audit_backend']
    checked_sha(Path(planning['checkpoint']), experiment['checkpoint_sha256'])
    seeds = experiment.get('seeds', planning['budget']['seeds'])
    planning['budget']['seeds'] = seeds
    bare = deepcopy(planning)
    bare['budget']['sampling'].update(guide_steps=0, task_metric=False, local_metric='none')
    holdout_path = args.holdout.resolve() if args.holdout is not None else ROOT / experiment['holdout_manifest']
    holdout = read_json(holdout_path)
    if not holdout['passed'] or not holdout['problems']:
        raise ValueError('Missing usable frozen task manifest')
    frozen = experiment['scope'] == 'PAPER_FROZEN_TEST24'
    if frozen:
        strata = Counter(problem['stratum'] for problem in holdout['problems'])
        if (holdout.get('source_kind') != 'FROZEN_TEST24' or holdout['config_sha256'] != sha256(args.config) or
            holdout['candidate_seeds'] != seeds or len(seeds) != 3 or
            strata != {stratum['name']: 6 for stratum in experiment['strata']} or len(holdout['problems']) != 24):
            raise ValueError('P1 task stratification, seed, or freeze mismatch')
    for problem in holdout['problems']:
        task_path = holdout_path.parent / problem['path']
        checked_sha(task_path, problem['sha256'])
        task = read_json(task_path)
        if frozen and task['split'] != 'TEST':
            raise ValueError('A frozen test task is not marked TEST')
        checked_sha(task_path.parent / task['initial']['snapshot_file'], problem['initial_state_sha256'])
    source = source_digest()
    inputs = dict(experiment=experiment, source_hash=source, runner_sha256=sha256(Path(__file__)),
                  base_planning_sha256=sha256(planning_path), profile_sha256=sha256(Path(planning['profile'])),
                  holdout_sha256=sha256(holdout_path), checkpoint_sha256=experiment['checkpoint_sha256'], seeds=seeds,
                  holdout_manifest=str(holdout_path))
    if frozen:
        inputs['analysis_sha256'] = sha256(ROOT / 'scripts/ffgd_analyze_joint_pair_test.py')
        inputs['protocol_sha256'] = sha256(ROOT / 'paper/EXPERIMENT_TEST24_PROTOCOL.md')
    input_path = output / 'inputs.json'
    if input_path.exists() and read_json(input_path) != inputs:
        raise ValueError('Use a distinct output directory when code or experiment inputs change')
    write_json(input_path, inputs)
    for method in METHODS:
        write_json(output / f'{method}_plan.json', bare if method == 'bare' else planning)
    tasks = []
    names = tuple(METHODS)
    requested = len(holdout['problems'])
    def record_progress(completed_tasks, additional_stages=0):
        completed_stages = len(names) * completed_tasks + additional_stages
        write_json(output / 'progress.json', dict(
            completed_tasks=completed_tasks, requested_tasks=requested, completed_stages=completed_stages,
            requested_stages=len(names)*requested, completed_candidates=len(seeds)*completed_stages,
            requested_candidates=len(seeds)*len(names)*requested))
    for index, problem in enumerate(holdout['problems']):
        task_path = holdout_path.parent / problem['path']
        checked_sha(task_path, problem['sha256'])
        task = read_json(task_path)
        snapshot = task_path.parent / task['initial']['snapshot_file']
        checked_sha(snapshot, problem['initial_state_sha256'])
        task_output = output / 'tasks' / task['id']
        task_output.mkdir(parents=True, exist_ok=True)
        order = names[index % len(names):] + names[:index % len(names)]
        stages = {}
        for name in order:
            stages[name] = run_stage(task_output, task_path, experiment, name, seeds, source)
            record_progress(len(tasks), len(stages))
        check_pair(stages, experiment)
        tasks.append(dict(id=task['id'], duration_seconds=task['task']['duration'], public_problem=str(task_path),
                          problem_sha256=problem['sha256'], initial_state_sha256=problem['initial_state_sha256'],
                          stratum=problem.get('stratum'), nonstraight=problem.get('nonstraight'),
                          hint_resolution_rad=problem.get('hint_resolution_rad'), order=order, stages=stages))
        record_progress(len(tasks))
    if len({task['id'] for task in tasks}) != len(tasks):
        raise ValueError('Repeated tasks in the frozen manifest')
    write_json(output / 'comparison.json', dict(inputs=inputs, tasks=tasks, summary=summarize(tasks)))


if __name__ == '__main__':
    main()
