"""Run the registered synchronous Hint16 comparison on the frozen V1 EMA."""
from collections import Counter
from copy import deepcopy
from functools import partial
from pathlib import Path
import subprocess
import sys

import mujoco
import numpy as np
import torch

from ..api import boundary_codec
from ..architecture_guard import LegacySentinel
from ..contracts import TaskSpec
from ..data import _joint_pair_control
from ..orchestration import atomic_json
from ..physics import DifferentiableTree, tensor
from ..propagation import Propagator, native_subtree_momentum
from ..robot import Robot
from ..temporal import pose_errors
from .campaign import done
from .hints import PathEndpoint, endpoint_jacobian, reference_controls, synchronous_hints
from .history import check_digest, digest, read_json


HINTS = ('H0', 'H1')
METHOD_ORDER = ('guided', 'quintic', 'post', 'bare')


def _protocol(work):
    config_file = work.root / work.config['s1_config']
    config = read_json(config_file)
    if config['schema'] != 'ffgd_hint16_spec_v1':
        raise ValueError('Expected the registered synchronous Hint16 protocol')
    preset = work.root / config['generator_preset']
    protocol = dict(read_json(preset), **config)
    profile = work.root / protocol['profile']
    protocol['numerical_profile'] = read_json(profile)
    return protocol, config_file, preset, profile


def verify_endpoint(work):
    protocol, config_file, _, _ = _protocol(work)
    command = [sys.executable, '-m', 'pytest', '-q', 'ffgd/tests/test_v2_public_hint.py']
    run = subprocess.run(command, cwd=work.root, capture_output=True, encoding='utf-8', errors='replace')
    log = work.log_dir / 'endpoint_tests.log'
    log.write_text(run.stdout + run.stderr, encoding='utf-8')
    if run.returncode:
        raise ValueError(f'Public endpoint tests failed: {log}')
    report = work.output / 'diagnostics/endpoint_contract.json'
    atomic_json(report, dict(schema='ffgd_endpoint_contract_v2', modes=['H0', 'H1'],
                             allowed_inputs=['robot', 'complete_initial_snapshot', 'public_dual_tip_task'],
                             hint_dimension=17, normalized_se3_residual_dimension=12,
                             reference_control_shape=[24, 17], synchronized_reference=True,
                             solver='bounded_damped_least_squares_exact_path_jacobian',
                             fallback='H0', estimator_budget=protocol['hint'], config_sha256=digest(config_file),
                             tests=dict(command=command, log=str(log), exit_code=run.returncode,
                                        summary=run.stdout.strip().splitlines()[-1])))
    return done([report, log], '公开 H0/H1 接口与 12×17 路径 Jacobian 的测试通过')


def calibrate_endpoint(work):
    from ffgd_freeze_joint_pair_test import fixed_base_hint, start_snapshot, world_targets

    torch.set_num_threads(1)
    protocol, config_file, _, profile_file = _protocol(work)
    prep = protocol['calibration']
    profile = protocol['numerical_profile']
    parameters = protocol['hint']
    robot = Robot()
    cases = []
    modes = ('synchronous', 'continuum_first', 'rigid_first')
    for index, duration in enumerate(prep['durations_seconds']):
        seed = [prep['seed'], index]
        rng = np.random.default_rng(np.random.SeedSequence(seed))
        low, high = robot.lower + .04, robot.upper - .04
        start = np.clip(robot.spec.planner_zero + rng.uniform(-.28, .28, 17), low, high)
        end = np.clip(start + rng.uniform(-.38, .38, 17), low, high)
        snapshot = start_snapshot(robot, start)
        codec = boundary_codec(robot, snapshot, duration, 24, origin='initial_position', parameter_basis='interior_cosine')
        prop = Propagator(DifferentiableTree(robot), snapshot)
        reference = _joint_pair_control(start, end, 24)
        full_states, _ = prop.native_rollout(codec, codec.encode(reference), prep['validation_intervals'])
        native = robot.new_data()
        native.qpos[:] = full_states[-1]
        mujoco.mj_kinematics(robot.model, native)
        task = TaskSpec(duration, world_targets(robot, native, duration, profile))
        resolution = protocol['near_hint_resolution_rad'] if index % 2 == 0 else protocol['coarse_hint_resolution_rad']
        legacy_goal, _, _ = fixed_base_hint(robot, prop.initial_q, task.poses, resolution)
        measured = synchronous_hints(robot, snapshot, task, resolution=resolution, **parameters)
        np.testing.assert_array_equal(measured['h0']['goal'], legacy_goal)
        if (measured['costs']['jacobian_evaluations'] > 4 or measured['costs']['trial_path_evaluations'] > 8
                or measured['costs']['initial_path_evaluations'] != 1):
            raise ValueError('Endpoint estimator exceeded a registered calibration budget')

        solver = PathEndpoint(robot, snapshot, task, parameters['intervals'])
        checks = []
        for mode in modes:
            direction_check = []
            q = tensor(.7 * end + .3 * start).requires_grad_(True)
            _, state, _, residual = solver._evaluate(q, mode, None)
            jac = endpoint_jacobian(residual, q)
            for _ in range(3):
                direction = rng.normal(size=17)
                direction /= np.linalg.norm(direction)
                step = prep['finite_difference_step_rad']
                with torch.no_grad():
                    plus = solver._evaluate(q + step * tensor(direction), mode, None)[3].numpy()
                    minus = solver._evaluate(q - step * tensor(direction), mode, None)[3].numpy()
                numeric = (plus - minus) / (2 * step)
                error = float(np.linalg.norm(jac @ direction - numeric) / max(1., np.linalg.norm(numeric)))
                direction_check.append(error)
            if max(direction_check) > prep['jacobian_relative_tolerance']:
                raise ValueError(f'Endpoint Jacobian mismatch in independent calibration {seed}, {mode}: {direction_check}')

            control = reference_controls(solver.codec, prop.initial_q, q.detach().numpy(), mode)
            free = solver.codec.encode(control)
            boundaries = np.array([solver.codec.evaluate(free, [0., duration], derivative)
                                   for derivative in (1, 2)])
            derivative_error = float(np.max(np.abs(boundaries)))
            start_error = float(np.max(np.abs(control[:3] - prop.initial_q)))
            if max(derivative_error, start_error) > 1e-10:
                raise ValueError('Reference mode violated the static endpoint conditions')
            states, velocities = solver.prop.native_rollout(solver.codec, free, len(solver.grid)-1, solver.grid)
            native_terminal = states[-1]
            native_difference = float(np.max(np.abs(state.detach().numpy() - native_terminal)))
            if native_difference > 1e-10:
                raise ValueError('Native and differentiable endpoint propagation disagree')

            momentum_difference = np.zeros(6)
            for native_state, velocity in zip(states, velocities):
                native.qpos[:], native.qvel[:] = native_state, velocity
                momentum_difference = np.maximum(momentum_difference, np.abs(native_subtree_momentum(robot, native)))
            if (np.linalg.norm(momentum_difference[:3]) > profile['momentum_linear_kg_m_s']
                    or np.linalg.norm(momentum_difference[3:]) > profile['momentum_angular_kg_m2_s']):
                raise ValueError('Native reference exceeded the historical momentum thresholds')

            # Compare the estimator grid with a denser native rollout of the same curve.
            dense_states, _ = solver.prop.native_rollout(solver.codec, free, prep['validation_intervals'])
            native.qpos[:] = dense_states[-1]
            mujoco.mj_kinematics(robot.model, native)
            dense_targets = world_targets(robot, native, duration, profile)
            native.qpos[:] = native_terminal
            mujoco.mj_kinematics(robot.model, native)
            pose_differences = [pose_errors(robot, native, target) for target in dense_targets]
            max_position = max(error[0] for error in pose_differences)
            max_rotation = max(error[1] for error in pose_differences)
            if max_position > profile['prop_position_m'] or max_rotation > profile['prop_rotation_rad']:
                raise ValueError(f'Estimator grid exceeds native pose thresholds for {seed}, {mode}')
            checks.append(dict(mode=mode, jacobian_shape=list(jac.shape), relative_jacobian_errors=direction_check,
                               endpoint_derivative_error=derivative_error, start_error=start_error,
                               same_grid_native_error=native_difference, dense_tip_position_m=max_position,
                               dense_tip_rotation_rad=max_rotation, absolute_momentum_error=momentum_difference.tolist()))

        cases.append(dict(seed=seed, duration_seconds=duration, checks=checks, estimate=measured))
        work.progress(dict(calibrated_tasks=len(cases), requested_calibration_tasks=len(prep['durations_seconds'])))
    report = work.output / 'diagnostics/endpoint_calibration.json'
    atomic_json(report, dict(schema='ffgd_endpoint_calibration_v2', calibration=prep, parameters=parameters,
                             profile_sha256=digest(profile_file), protocol_sha256=digest(config_file), records=cases,
                             outcomes=dict(Counter(row['estimate']['status'] for row in cases))))
    return done([report], f'{len(cases)} 个独立校准任务的 Jacobian、边界及原生传播通过', calibration_tasks=len(cases))


def freeze_hint_tasks(work):
    from ffgd_v2_hint16 import _initial_positions, _planner_snapshot, _replace_file, freeze_hint16

    torch.set_num_threads(1)
    protocol, config_file, generator_file, profile_file = _protocol(work)
    output = work.output / 'diagnostics/hint16'
    output.mkdir(parents=True, exist_ok=True)
    history = work.config['history']
    previous = (work.root / history['workspace']).resolve()
    checkpoint = previous / history['checkpoint']
    calibration = work.output / 'diagnostics/endpoint_calibration.json'
    if read_json(calibration)['protocol_sha256'] != digest(config_file):
        raise ValueError('Hint16 endpoint settings have changed since independent calibration')
    check_digest(checkpoint, history['checkpoint_sha256'])
    planner_file = work.root / protocol['planning_config']
    _, source = _planner_snapshot(work.root, output)
    old_manifest = work.root / 'artifacts/ffgd/v2_campaign/S1/work/public/holdout_manifest.json'
    other_starts = []
    old_hash = None
    if old_manifest.is_file():
        old_hash = digest(old_manifest)
        for row in read_json(old_manifest)['problems']:
            prior_case = old_manifest.parent / row['path']
            check_digest(prior_case, row['sha256'])
            other_starts.append(_initial_positions(prior_case))

    protocol_path = output / 'protocol.json'
    _replace_file(protocol_path, dict(schema='ffgd_frozen_hint16_protocol_v2', protocol=protocol,
                  identities=dict(config_sha256=digest(config_file), generator_sha256=digest(generator_file),
                                  generator_source_sha256=digest(work.root/'scripts/ffgd_freeze_joint_pair_test.py'),
                                  profile_sha256=digest(profile_file), checkpoint_sha256=digest(checkpoint),
                                  planning_sha256=digest(planner_file), planner_source_sha256=source,
                                  hint_source_sha256=digest(work.root/'ffgd/v2/hints.py'),
                                  calibration_sha256=digest(calibration), previous_hint16_sha256=old_hash),
                  request_order=[[hint, method] for hint in HINTS for method in METHOD_ORDER],
                  request_order_rotation='by_task_index', seed_namespace=[2],
                  frontend_billing=dict(reuse_per_task=True, charge_per_method_wall=True, shared_backend_caps=True),
                  decision=dict(near_gain=0.20, bare_position_reduction=0.50, require_reference_improvement=True)))
    spec = dict(protocol_sha256=digest(protocol_path), test24_sha256=history['holdout_sha256'])
    _, manifest = freeze_hint16(work.root, output, previous, history['test24'], protocol, spec, work.progress,
                                publish_nominal=False, seed_namespace=(2,), extra_excluded_starts=other_starts,
                                id_prefix='hint16_sync')
    strata = Counter((row['stratum'], row['nonstraight']) for row in manifest['problems'])
    if len(strata) != 8 or set(strata.values()) != {2} or len(set(manifest['candidate_seeds'])) != 3:
        raise ValueError('Hint16 must have two distinct straight and two nonstraight tasks per stratum')
    for row in manifest['problems']:
        public = read_json(output / 'public' / row['path'])
        if public['split'] != 'DEV' or 'nominal_joint_goal' in public['task'] or 'witness' in str(public).lower():
            raise ValueError('The public Hint16 task carries private construction information')
        hidden = output / 'offline_witnesses' / row['id']
        hashes = read_json(hidden / 'identity.json')
        check_digest(hidden / 'witness.npz', hashes['witness_sha256'])
        validation = hidden / 'witness_validation.json'
        check_digest(validation, hashes['report_sha256'])
        report = read_json(validation)
        if report['status'] != 'PLAN_VALID' or not report['input_unchanged'] or not all(report['gates'].values()):
            raise ValueError(f"No strict independent witness for {row['id']}")

    manifest_file = output / 'manifest.json'
    _replace_file(manifest_file, dict(manifest, schema='ffgd_hint16_sync_manifest_v2', public_root='public',
                                     private_witnesses_verified=len(manifest['problems']), excluded_archived_hint16=len(other_starts)))
    return done([manifest_file, protocol_path, output/'planner_identity.json'],
                '冻结 16 个独立公开任务及三枚配对种子，离线见证全部通过严格验收', hint16_frozen_tasks=16)


def _measure_hint(task_file, file, row, protocol):
    from ..problem_io import load_problem

    snapshot_path = task_file.parent / read_json(task_file)['initial']['snapshot_file']
    inputs = dict(problem_sha256=check_digest(task_file, row['sha256']),
                  initial_sha256=check_digest(snapshot_path, row['initial_state_sha256']), parameters=protocol['hint'])
    if file.is_file():
        previous = read_json(file)
        if previous['inputs'] != inputs:
            raise ValueError(f'Cached Hint16 frontend differs from frozen task and solver settings: {file}')
        return previous
    guard = LegacySentinel(allowed_data_reads=[task_file, snapshot_path], call_backend='trace')
    with guard:
        robot, snapshot, task, _ = load_problem(task_file)
        measured = synchronous_hints(robot, snapshot, task, resolution=row['hint_resolution_rad'], **protocol['hint'])
    report = guard.report()
    if report['forbidden_calls'] or not report['file_audit_enforced']:
        raise ValueError('Online estimator must only access the frozen public inputs')
    measured.update(inputs=inputs, architecture_audit=report)
    atomic_json(file, measured)
    return measured


def _failed_process_group(run_folder, method, seeds, duration):
    from ffgd_verify_multimodal import metrics

    attempts = [read_json(path) for path in sorted(run_folder.glob(f'{method}_attempt_*.json'))]
    if not attempts or any(attempt['run'] is not None for attempt in attempts):
        return None
    timeout = attempts[-1]['status'] == 'PROCESS_TIMEOUT'
    native_failure = len(attempts) == 2 and all(attempt['exit_code'] & 0xFFFFFFFF == 0xC0000005 for attempt in attempts)
    if not timeout and not native_failure:
        return None
    status = 'PROCESS_TIMEOUT' if timeout else 'NATIVE_PROCESS_FAILED'
    records = [dict(metrics(dict(seed=seed, index=index, status=status), duration), failures=[status],
                    query_counters={}, ddim_noise_levels=None, validation_elapsed_seconds=None,
                    query_counters_incomplete=True) for index, seed in enumerate(seeds)]
    return dict(run=None, records=records, selection=None, runtime_attempts=attempts,
                unit_wall_seconds=sum(attempt['elapsed_seconds'] for attempt in attempts), planning_wall_seconds=None)


def _run_methods(work, output, case, manifest_file, frozen, planning_file, checkpoint, profile, progress):
    from ffgd_compare_joint_pairs import check_pair, run_stage
    from ffgd_v2_hint16 import _audit_noise, _check_public_case, _replace_file, _write_shifted_problem
    from ffgd_verify_multimodal import invoke_cli

    protocol, identities = frozen['protocol'], frozen['identities']
    seeds = protocol['candidate_seeds']
    check_digest(planning_file, identities['planning_sha256'])
    fixed_path = _check_public_case(manifest_file.parent / 'public', case)
    case_dir = output / 'comparison' / case['id']
    estimate_file = case_dir / 'endpoint_estimates.json'
    estimate = _measure_hint(fixed_path, estimate_file, case, protocol)
    base = read_json(planning_file)
    base.update(checkpoint=str(checkpoint), profile=str(profile), call_audit_backend=protocol['call_audit_backend'])
    base['budget']['seeds'] = seeds
    limit = base['budget']['max_wall_seconds']
    planning = {}
    for name, estimate_key in zip(HINTS, ('h0', 'h1')):
        variant = case_dir / name
        path = _write_shifted_problem(fixed_path, variant / 'public/problem.json', estimate[estimate_key]['goal'])
        frontend = estimate['fixed']['wall_seconds'] if name == 'H0' else estimate['wall_seconds']
        plan = deepcopy(base)
        budget = plan['budget']
        budget['max_wall_seconds'] = limit - frontend
        if budget['max_wall_seconds'] <= 0:
            raise ValueError(f'Endpoint hint alone exceeded the declared per-method wall cap: {name}')
        bare = deepcopy(plan)
        bare['budget']['sampling'].update(guide_steps=0, task_metric=False, local_metric='none')
        for method in METHOD_ORDER:
            _replace_file(variant / f'{method}_plan.json', bare if method == 'bare' else plan)
        planning[name] = dict(variant=variant, path=path, frontend=frontend, budget=budget)

    order = frozen['request_order']
    offset = case['request_order_index'] % len(order)
    order = order[offset:] + order[:offset]
    by_hint = {hint: {} for hint in HINTS}
    planner_source = identities['planner_source_sha256']
    for hint, method in order:
        settings = planning[hint]
        folder = settings['variant'] / 'runs' / case['id']
        folder.mkdir(parents=True, exist_ok=True)
        receipt = settings['variant'] / f'{method}_stage.json'
        identity = dict(protocol_sha256=digest(output/'protocol.json'), public_sha256=digest(settings['path']),
                        plan_sha256=digest(settings['variant']/f'{method}_plan.json'), planner_source_sha256=planner_source,
                        seeds=seeds, method=method)
        if receipt.is_file():
            stage = read_json(receipt)
            if stage['identity'] != identity:
                raise ValueError(f'Completed Hint16 method request changed: {receipt}')
            for index_file, sha in stage['run_files'].items():
                check_digest(index_file, sha)
        else:
            progress(case['id'], hint, method, False)
            invoke = partial(invoke_cli, cwd=output/'source', timeout=limit+75, record_elapsed=True)
            try:
                stage = run_stage(folder, settings['path'], protocol, method, seeds, planner_source,
                                  invoke=invoke, require_full_updates=False)
            except RuntimeError:
                stage = _failed_process_group(folder, method, seeds, case['duration_seconds'])
                if stage is None:
                    raise
            run = None if stage['run'] is None else Path(stage['run'])
            evidence = [*folder.glob(f'{method}_attempt_*.*')]
            if run is not None:
                evidence.extend(run / name for name in ('manifest.json', 'planning_manifest.json', 'planning_result.json',
                                                        'architecture_sentinel.json', 'submitted_problem.json'))
            stage.update(identity=identity, run_files={str(path): digest(path) for path in evidence},
                         frontend_seconds=settings['frontend'], method_wall_cap_seconds=limit,
                         backend_planning_wall_cap_seconds=settings['budget']['max_wall_seconds'],
                         augmented_unit_wall_seconds=stage['unit_wall_seconds']+settings['frontend'])
            for index, row in enumerate(stage['records']):
                if row['seed'] != seeds[index]:
                    raise ValueError('Backend returned an unpaired seed')
                row['request_id'] = f"{case['id']}/{hint}/{method}/{index}"
                stamp = row['validation_elapsed_seconds']
                row['validation_elapsed_with_frontend_seconds'] = None if stamp is None else stamp+settings['frontend']
            atomic_json(receipt, stage)
        by_hint[hint][method] = stage
        progress(case['id'], hint, method, True)
    for stages in by_hint.values():
        if all(stage['run'] is not None for stage in stages.values()):
            check_pair(stages, protocol)
    _audit_noise(by_hint)
    return dict(case, arms=by_hint, order=order, estimate_path=str(estimate_file), estimate_sha256=digest(estimate_file))


def compare_hints(work):
    from ffgd_compare_joint_pairs import CAP_COUNTERS, source_digest
    from ffgd_v2_hint16 import _replace_file

    torch.set_num_threads(1)
    output = work.output / 'diagnostics/hint16'
    manifest_file = output / 'manifest.json'
    manifest = read_json(manifest_file)
    protocol_file = output / 'protocol.json'
    check_digest(protocol_file, manifest['inputs']['protocol_sha256'])
    frozen = read_json(protocol_file)
    protocol, identities = frozen['protocol'], frozen['identities']
    if source_digest(output/'source') != identities['planner_source_sha256']:
        raise ValueError('The frozen Hint16 planning source differs from the protocol')
    check_digest(work.root/'ffgd/v2/hints.py', identities['hint_source_sha256'])
    history = work.config['history']
    checkpoint = (work.root / history['workspace'] / history['checkpoint']).resolve()
    check_digest(checkpoint, identities['checkpoint_sha256'])
    profile = (work.root / protocol['profile']).resolve()
    check_digest(profile, identities['profile_sha256'])
    planning_file = work.root / protocol['planning_config']
    cases = []
    completed = set()
    for case in manifest['problems']:
        for hint, method in frozen['request_order']:
            if (output/'comparison'/case['id']/hint/f'{method}_stage.json').is_file():
                completed.add((case['id'], hint, method))

    def progress(task_id, hint, method, finished):
        if finished:
            completed.add((task_id, hint, method))
        work.progress(dict(operation='PAIRED_SYNCHRONOUS_HINT16', completed_candidates=3*len(completed),
                           requested_candidates=384, completed_method_tasks=len(completed), task_id=task_id,
                           hint=hint, method=method))

    for index, row in enumerate(manifest['problems']):
        case = dict(row, request_order_index=index)
        cases.append(_run_methods(work, output, case, manifest_file, frozen, planning_file, checkpoint, profile, progress))
    records = [(hint, method, row) for case in cases for hint, stages in case['arms'].items()
               for method, stage in stages.items() for row in stage['records']]
    ids = {row['request_id'] for _, _, row in records}
    optimized = [(hint, method, row) for hint, method, row in records if method != 'bare']
    if len(records) != 384 or len(ids) != 384 or len(optimized) != 288:
        raise ValueError('Hint16 candidate request denominator or identity mismatch')
    caps = protocol['physical_budget']
    maximum_observed = {key: max(row['query_counters'].get(counter, 0) for _, _, row in optimized)
                        for key, counter in CAP_COUNTERS.items()}
    if any(maximum_observed[key] > limit for key, limit in caps.items()):
        raise ValueError('V1 comparison exceeded its shared physical cap')

    estimate_files = [Path(case['estimate_path']) for case in cases]
    estimates = [read_json(file) for file in estimate_files]
    if (len(set(estimate_files)) != 16 or any(row['costs']['initial_path_evaluations'] != 1
             or row['costs']['trial_path_evaluations'] > 8 or row['costs']['jacobian_evaluations'] > 4 for row in estimates)):
        raise ValueError('Hint16 repeated its front-end or exceeded the declared estimation budget')
    comparison, audit = output/'comparison.json', output/'budget_audit.json'
    _replace_file(comparison, dict(schema='ffgd_hint16_sync_comparison_v2', cases=cases,
                                  manifest_sha256=digest(manifest_file), protocol_sha256=digest(protocol_file)))
    _replace_file(audit, dict(requested_candidates=384, optimized_requests=288, observed_maximum_backend=maximum_observed,
                            backend_cap=caps, frontend_solves=len(estimates), frontend_reused_per_task=True,
                            configured_ddim_steps=32, checkpoint_sha256=digest(checkpoint),
                            exact_request_counts=dict(Counter(hint for hint, _, _ in records)),
                            outcome_counts=dict(Counter(row['status'] for _, _, row in records)),
                            missing_counters_due_to_terminal_process_failure=sum(
                                row.get('query_counters_incomplete', False) for _, _, row in records),
                            observed_network_call_counts=dict(Counter(str(row['network_calls']) for _, _, row in records)),
                            pose_validator_calls=sum(row['input_unchanged'] is True for _, _, row in records)))
    return done([comparison, audit, *estimate_files], '384 条同种子候选、288 条优化预算及 16 次前端求解已核验',
                completed_candidates=384, completed_method_tasks=128)


def analyze_hints(work):
    from ffgd_analyze_joint_pair_test import method_stats, paired_change
    from ffgd_compare_joint_pairs import distribution
    from ffgd_v2_hint16 import _gate, _replace_file

    output = work.output / 'diagnostics/hint16'
    protocol = read_json(output/'protocol.json')['protocol']
    comparison = output / 'comparison.json'
    cases = read_json(comparison)['cases']
    rng = np.random.default_rng(protocol['paired_bootstrap_seed'])
    strata = [[index for index, case in enumerate(cases) if case['stratum'] == layer['name']]
              for layer in protocol['strata']]
    bootstrap = np.concatenate([rng.choice(indices, (protocol['paired_bootstrap_replicates'], len(indices)))
                                for indices in strata], axis=1)
    divisor = len(protocol['candidate_seeds'])

    def counts(hint, method, gate='strict'):
        return np.array([sum(_gate(row, gate, protocol) for row in case['arms'][hint][method]['records']) for case in cases])

    estimates = [read_json(case['estimate_path']) for case in cases]
    summary, contrasts, frontend = {}, {}, {}
    for hint in HINTS:
        tasks = []
        for case in cases:
            stages = deepcopy(case['arms'][hint])
            for stage in stages.values():
                stage['unit_wall_seconds'] = stage['augmented_unit_wall_seconds']
                for row in stage['records']:
                    row['validation_elapsed_seconds'] = row['validation_elapsed_with_frontend_seconds']
            tasks.append(dict(stages=stages))
        summary[hint] = {method: method_stats(tasks, method, protocol['wall_checkpoints_seconds']) for method in METHOD_ORDER}
        for method in METHOD_ORDER:
            method_rows = [row for task in tasks for row in task['stages'][method]['records']]
            summary[hint][method].update(near_passes=int(counts(hint, method, 'near').sum()),
                                         measured_pose=sum(row['terminal_position_mm'] is not None for row in method_rows))
        reference = [item[hint.lower()]['tips'] for item in estimates]
        frontend[hint] = dict(reference_position_error_m=distribution(max(tip['position_error_m'] for tip in row) for row in reference),
                              reference_rotation_error_rad=distribution(max(tip['rotation_error_rad'] for tip in row) for row in reference),
                              wall_seconds=distribution(item['fixed']['wall_seconds'] if hint == 'H0' else item['wall_seconds']
                                                        for item in estimates))

    for method in METHOD_ORDER:
        contrasts[f'H1_minus_H0_{method}'] = {gate: paired_change(counts('H1', method, gate), counts('H0', method, gate),
                                                                 bootstrap, divisor) for gate in ('strict', 'near')}
    for name, first, second in (('C_minus_B', 'post', 'quintic'), ('A_minus_C', 'guided', 'post'), ('A_minus_D', 'guided', 'bare')):
        differences = {hint: counts(hint, first) - counts(hint, second) for hint in HINTS}
        contrasts[name] = {hint: paired_change(counts(hint, first), counts(hint, second), bootstrap, divisor) for hint in HINTS}
        contrasts[name]['interaction_H1_minus_H0'] = paired_change(differences['H1'], differences['H0'], bootstrap, divisor)
    frontend['estimator_outcomes'] = dict(Counter(item['status'] for item in estimates))
    frontend['estimator_calls'] = {key: distribution(item['costs'][key] for item in estimates) for key in estimates[0]['costs']}
    analysis = output / 'analysis.json'
    _replace_file(analysis, dict(schema='ffgd_hint16_sync_analysis_v2', comparison_sha256=digest(comparison),
                                 independent_tasks=len(cases), candidate_seeds=protocol['candidate_seeds'],
                                 methods=summary, frontend=frontend, paired_contrasts=contrasts))
    report = output / 'report.md'
    lines = ['# Hint16 终点提示诊断', '',
             '16 个独立开发任务各运行三枚配对种子。每个提示下的优化方法共用 12/12/36 后端预算。',
             'H1 的路径传播及 Jacobian 调用单独记账，每种方法的墙钟计入一次等价前端耗时。', '',
             '| 提示 | 方法 | 严格通过 / 请求 | 近似命中 / 请求 | 至少一条严格通过的任务 / 16 |',
             '|---|---|---:|---:|---:|']
    for hint in HINTS:
        for method, label in zip(METHOD_ORDER, 'ABCD'):
            values = summary[hint][method]
            lines.append(f"| {hint} | {label} | {values['candidate_passes']}/{values['candidates']} | "
                         f"{values['near_passes']}/{values['candidates']} | {values['tasks_passed']}/16 |")
    lines += ['', f"纯扩散近似命中率的配对变化为 {100*contrasts['H1_minus_H0_bare']['near']['difference']:+.2f} 个百分点。",
              'A−D 同时包含额外物理计算。C−B 衡量扩散初值，A−C 衡量引导时机。',
              '配对区间按任务分层重采样。完整交互、失败门和耗时见 [analysis.json](analysis.json)。',
              '各任务未优化参考的双端位姿误差及调用记录见 [comparison.json](comparison.json)。', '']
    contents = '\n'.join(lines)
    if report.is_file() and report.read_text(encoding='utf-8') != contents:
        raise ValueError('Hint16 report differs from the committed diagnostics')
    if not report.is_file():
        report.write_text(contents, encoding='utf-8')
    return done([analysis, report], '开发集提示、学习初值及引导时机的配对效果和交互已复算')


def choose_endpoint(work):
    from ffgd_v2_hint16 import _replace_file

    output = work.output / 'diagnostics/hint16'
    frozen = read_json(output/'protocol.json')
    analysis_file = output/'analysis.json'
    analysis = read_json(analysis_file)
    rule, summary = frozen['decision'], analysis['methods']
    near_gain = analysis['paired_contrasts']['H1_minus_H0_bare']['near']['difference']
    bare = [summary[hint]['bare']['all_candidates']['terminal_position_mm'] for hint in HINTS]
    reduction = None if any(row is None for row in bare) or bare[0]['median'] == 0 else 1. - bare[1]['median']/bare[0]['median']
    reference = [analysis['frontend'][hint]['reference_position_error_m']['median'] for hint in HINTS]
    use_h1 = reference[1] < reference[0] and (near_gain >= rule['near_gain'] or (
        reduction is not None and reduction >= rule['bare_position_reduction'] and near_gain >= 0))
    strategy = 'H1' if use_h1 else 'H0'
    decision = work.output / 'diagnostics/endpoint_decision.json'
    _replace_file(decision, dict(schema='ffgd_endpoint_decision_v2', source_sha256=digest(analysis_file),
                                strategy=strategy, reference_mode='synchronous', fallback='H0',
                                estimator_settings=frozen['protocol']['hint'],
                                default_quantization_rad=frozen['protocol']['near_hint_resolution_rad'],
                                optional_hint_mask=True, rule=rule, observed_near_gain=near_gain,
                                observed_median_bare_position_reduction=reduction, reference_medians_m=reference,
                                scope='Hint16 development diagnostics; formal generalization remains unmeasured'))
    return done([decision], f'按冻结开发判据选择 {strategy} 提示，进入任务一致性条件和数据阶段', hint_strategy=strategy)
