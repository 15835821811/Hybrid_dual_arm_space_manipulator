"""Freeze Hint16 and measure public endpoint conditions on the unchanged V1 EMA."""
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from functools import partial
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

import numpy as np
import psutil
import torch

from ffgd.architecture_guard import LegacySentinel
from ffgd.geometry import Geometry
from ffgd.orchestration import atomic_json
from ffgd.physics import DifferentiableTree
from ffgd.problem_io import load_problem
from ffgd.robot import Robot
from ffgd.v2.hints import estimate_endpoint
from ffgd.v2.history import check_digest, digest, read_json
from ffgd_analyze_joint_pair_test import method_stats, paired_change
from ffgd_compare_joint_pairs import CAP_COUNTERS, METHODS, check_pair, distribution, run_stage, source_digest
from ffgd_freeze_joint_pair_test import SphereProbe, certify, propose
from ffgd_verify_multimodal import invoke_cli


ARMS = ('fixed', 'floating_unbilled', 'floating_matched')


def _replace_file(path, value):
    if path.is_file() and read_json(path) != value:
        raise ValueError(f'Frozen experiment input changed: {path}')
    if not path.is_file():
        atomic_json(path, value)


def _initial_positions(path):
    robot, snapshot, _, _ = load_problem(path)
    state = robot.restore(snapshot)
    return robot.Bplus @ state.qpos[robot.qpos_ids]


def _public_case(public, private, task_id, proposal, certified, protocol, record, *, publish_nominal=True):
    robot, initial, task, report = certified
    case = public / 'tasks' / task_id
    hidden = private / task_id
    case.mkdir(parents=True, exist_ok=True)
    hidden.mkdir(parents=True, exist_ok=True)
    poses = [dict(asdict(pose), position=pose.position.tolist(), rotation=pose.rotation.tolist()) for pose in task.poses]
    problem = dict(schema='ffgd_public_problem_v1', id=task_id, split='DEV', initial=dict(snapshot_file='initial_state.npz'),
                   task=dict(duration=task.duration, poses=poses, terminal_policy=task.terminal_policy),
                   scene=dict(spheres=[dict(center=proposal['center'].tolist(), radius=protocol['sphere_radius_m'])]))
    if publish_nominal:
        problem['task']['nominal_joint_goal'] = task.nominal_joint_goal.tolist()
    problem_file = case / 'problem.json'
    snapshot_file = case / 'initial_state.npz'
    atomic_json(problem_file, problem)
    np.savez_compressed(snapshot_file, state=initial.state, mask=initial.mask, model_hash=initial.model_hash)
    _, restored, _, _ = load_problem(problem_file)
    if not np.array_equal(restored.state, initial.state):
        raise ValueError(f'Public state changed on round trip: {task_id}')
    witness_file = hidden / 'witness.npz'
    report_file = hidden / 'witness_validation.json'
    np.savez_compressed(witness_file, control=proposal['control'], duration=task.duration)
    atomic_json(report_file, report)
    atomic_json(hidden / 'identity.json', dict(witness_sha256=digest(witness_file), report_sha256=digest(report_file)))
    row = dict(record, id=task_id, path=problem_file.relative_to(public).as_posix(), sha256=digest(problem_file),
               initial_state_sha256=digest(snapshot_file), scene_hash=robot.scene.identity,
               nearest_excluded_start_rad=proposal['nearest_start_infinity_norm_rad'],
               witness_clearance_m=report['minimum_clearance'])
    atomic_json(case / 'admission.json', row)
    return row


def _check_public_case(public, row):
    path = public / row['path']
    check_digest(path, row['sha256'])
    problem = read_json(path)
    if problem['split'] != 'DEV' or problem['id'] != row['id']:
        raise ValueError('Hint16 experiment requires an independent DEV problem')
    check_digest(path.parent / problem['initial']['snapshot_file'], row['initial_state_sha256'])
    return path


def freeze_hint16(root, work, previous, test24, protocol, spec, progress, *, publish_nominal=True,
                  seed_namespace=(), extra_excluded_starts=(), id_prefix='hint16'):
    public, private = work / 'public', work / 'offline_witnesses'
    manifest = public / 'holdout_manifest.json'
    if manifest.is_file():
        frozen = read_json(manifest)
        if frozen['inputs'] != spec or len(frozen['problems']) != 16:
            raise ValueError('Hint16 frozen identity changed')
        for row in frozen['problems']:
            _check_public_case(public, row)
        return manifest, frozen
    previous_families, prior = {}, []
    for key in ('prior_families', 'development_families'):
        selected = [info['requested_start'] for file in sorted((previous / protocol[key]).glob('*/family.json'))
                    if (info := read_json(file))['complete']]
        if not selected:
            raise ValueError(f'The exclusion audit requires V1 {key}')
        previous_families[key] = len(selected)
        prior.extend(selected)
    test24_manifest = root / test24 / 'frozen_v1/holdout_manifest.json'
    test24_rows = read_json(test24_manifest)['problems']
    prior.extend(_initial_positions(test24_manifest.parent / row['path']) for row in test24_rows)
    previous_families['frozen_test24'] = len(test24_rows)
    if len(extra_excluded_starts):
        prior.extend(extra_excluded_starts)
        previous_families['other_development_tasks'] = len(extra_excluded_starts)
    excluded = np.asarray(prior)
    robot = Robot()
    tree, geometry = DifferentiableTree(robot), Geometry(robot)
    probe = SphereProbe(protocol['sphere_radius_m'])
    rows = []
    all_attempts = []
    n = protocol['tasks_per_stratum']
    for slot in range(n):
        for layer, stratum in enumerate(protocol['strata']):
            task_id = f'{id_prefix}_{stratum["name"]}_{slot+1:02d}'
            case = public / 'tasks' / task_id
            admission = case / 'admission.json'
            ledger_file = case / 'generation_ledger.json'
            attempts = read_json(ledger_file) if ledger_file.is_file() else []
            if admission.is_file():
                row = read_json(admission)
            else:
                detour = slot in protocol['nonstraight_slots']
                resolution = protocol['near_hint_resolution_rad'] if slot < n//2 else protocol['coarse_hint_resolution_rad']
                durations = stratum['durations_seconds']
                duration = durations[(slot + layer) % len(durations)]
                for attempt in range(len(attempts), protocol['max_attempts_per_slot']):
                    rng = np.random.default_rng(np.random.SeedSequence([protocol['seed'], *seed_namespace, layer, slot, attempt]))
                    start = time.perf_counter()
                    proposal, reason = propose(protocol, stratum, duration, detour, resolution, robot, tree, geometry,
                                               probe, rng, excluded)
                    if reason is None:
                        certified, reason = certify(proposal, protocol, stratum, duration, attempt)
                    attempts.append(dict(id=task_id, attempt=attempt, reason=reason, wall_seconds=time.perf_counter()-start))
                    if reason is None:
                        row = _public_case(public, private, task_id, proposal, certified, protocol,
                                           dict(stratum=stratum['name'], duration_seconds=duration, nonstraight=detour,
                                                hint_resolution_rad=resolution, successful_attempt=attempt,
                                                certified_attempt=attempts[-1]), publish_nominal=publish_nominal)
                    atomic_json(ledger_file, attempts)
                    if reason is None:
                        break
                else:
                    raise RuntimeError(f'Hint16 offline task admission exhausted for {task_id}')
            if len(attempts) == row['successful_attempt']:
                attempts.append(row['certified_attempt'])
                atomic_json(ledger_file, attempts)
            if len(attempts) != row['successful_attempt'] + 1 or attempts[-1] != row['certified_attempt']:
                raise ValueError(f'Admission ledger differs from its receipt: {task_id}')
            case_path = _check_public_case(public, row)
            excluded = np.vstack((excluded, _initial_positions(case_path)))
            rows.append(row)
            all_attempts.extend(attempts)
            progress(dict(operation='FREEZE_HINT16', approved=len(rows), target=16, attempts=len(all_attempts)))
    count = Counter(row['stratum'] for row in rows)
    if len(rows) != 16 or len({r['scene_hash'] for r in rows}) != 16 or set(count.values()) != {4}:
        raise ValueError('Wrong Hint16 denominator or repeated scene')
    frozen = dict(schema='ffgd_hint16_holdout_v1', split='DEV', inputs=spec, candidate_seeds=protocol['candidate_seeds'],
                  exclusions=previous_families, strata=dict(count), rejections=dict(Counter(a['reason'] for a in all_attempts if a['reason'])),
                  generation_attempts=all_attempts, problems=rows)
    atomic_json(manifest, frozen)
    return manifest, frozen


def _planner_snapshot(root, work):
    target = work / 'source'
    identity = work / 'planner_identity.json'
    if identity.is_file():
        value = read_json(identity)
        if source_digest(target) != value['ffgd_sha256'] or Robot().physical_hash != value['robot_physical_hash']:
            raise ValueError('The pinned planning source changed on resume')
        return target, value['ffgd_sha256']
    work.mkdir(parents=True, exist_ok=True)
    pending = work / 'source_pending'
    if not target.is_dir():
        for path in ('ffgd', 'configs', 'model_test', 'dual_arm_space_robot_2026'):
            shutil.copytree(root / path, pending / path, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
        master = pending / 'docs/ffgd/MASTER.md'
        master.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / 'docs/ffgd/MASTER.md', master)
        os.replace(pending, target)
    source = source_digest(target)
    if source != source_digest(root):
        raise ValueError('Could not capture a consistent V1 planning source')
    stage_state = target / 'artifacts/ffgd/orchestration/state.json'
    if not stage_state.is_file():
        subprocess.run([sys.executable, '-c', 'from ffgd.orchestration import initialize; initialize()'], cwd=target, check=True)
    atomic_json(identity, dict(ffgd_sha256=source, robot_physical_hash=Robot().physical_hash))
    return target, source


def _public_estimate(task_file, measured_file, config, resolution):
    if measured_file.is_file():
        receipt = read_json(measured_file)
        check_digest(task_file, receipt['problem_sha256'])
        return receipt
    record = read_json(task_file)
    snapshot_file = task_file.parent / record['initial']['snapshot_file']
    guard = LegacySentinel(allowed_data_reads=[task_file, snapshot_file], call_backend='trace')
    with guard:
        robot, snapshot, task, _ = load_problem(task_file)
        estimate = estimate_endpoint(robot, snapshot, task, resolution=resolution, **config)
    if not np.allclose(estimate['fixed']['goal'], task.nominal_joint_goal, rtol=0., atol=1e-12):
        raise ValueError(f'Fixed IK differs from the frozen public task: {task_file}')
    receipt = dict(estimate, problem_sha256=digest(task_file), architecture_audit=guard.report())
    atomic_json(measured_file, receipt)
    return receipt


def _write_shifted_problem(task_file, shifted_file, goal):
    value = read_json(task_file)
    snap = value['initial']['snapshot_file']
    output_snapshot = shifted_file.parent / snap
    shifted_file.parent.mkdir(parents=True, exist_ok=True)
    if not output_snapshot.exists():
        pending = output_snapshot.with_suffix('.tmp')
        shutil.copyfile(task_file.parent / snap, pending)
        os.replace(pending, output_snapshot)
    check_digest(output_snapshot, digest(task_file.parent / snap))
    value['task']['nominal_joint_goal'] = goal
    _replace_file(shifted_file, value)
    return shifted_file


def _backend_plan(variant, planning, protocol, estimate, arm):
    effort = protocol['physical_budget']
    plan = deepcopy(planning)
    sampling = plan['budget']['sampling']
    if sampling['updates_per_step'] != 1 or sampling['line_trials'] != 2:
        raise ValueError('Hint16 cap translation requires one step and at most two trials per update')
    if arm == 'floating_matched':
        available = {key: cap-estimate['costs'][key] for key, cap in effort.items()}
        steps = min(available['gradient_evaluations'], available['local_metric_refreshes'], available['energy_evaluations']//3)
        if steps < 3:
            raise ValueError('Front-end estimate did not leave enough paired denoising steps')
        effort = dict(gradient_evaluations=steps, local_metric_refreshes=steps, energy_evaluations=3*steps)
        sampling['guide_steps'] = steps
    bare = deepcopy(plan)
    bare['budget']['sampling'].update(guide_steps=0, task_metric=False, local_metric='none')
    for method in METHODS:
        _replace_file(variant / f'{method}_plan.json', bare if method == 'bare' else plan)
    return dict(protocol, physical_budget=effort)


def _bill_stage(stage, estimate, arm, limit):
    frontend = {key: 0 if arm == 'fixed' else estimate['costs'][key] for key in CAP_COUNTERS}
    front_wall = estimate['fixed']['wall_seconds'] if arm == 'fixed' else estimate['wall_seconds']
    stage['frontend_seconds'] = front_wall
    stage['frontend_reused_per_task'] = frontend
    stage['common_fixed_base_kinematics_calls'] = estimate['fixed']['forward_kinematics_calls']
    stage['total_wall_seconds'] = stage['unit_wall_seconds'] + front_wall
    for row in stage['records']:
        combined = {key: frontend[key]+row['query_counters'].get(counter, 0) for key, counter in CAP_COUNTERS.items()}
        row['single_candidate_total_physics'] = combined
        row['validation_elapsed_with_frontend_seconds'] = (None if row['validation_elapsed_seconds'] is None
                                                            else row['validation_elapsed_seconds'] + front_wall)
        if arm != 'floating_unbilled' and any(combined[key] > cap for key, cap in limit.items()):
            raise ValueError(f'Total physical budget exceeded: {arm}, {stage["run"]}')


def _audit_noise(arms):
    for method in ('bare', 'post', 'guided'):
        for rows in zip(*(arm[method]['records'] for arm in arms.values())):
            for key in ('initial_noise_hash', 'ddim_noise_levels'):
                values = [row[key] for row in rows if row[key] is not None]
                if values and any(value != values[0] for value in values):
                    raise ValueError(f'The paired noise differs across Hint16 arms: {method}')


def compare(work, manifest_file, frozen, protocol, planning, source_root, source, progress):
    seeds = protocol['candidate_seeds']
    backend_invoke = partial(invoke_cli, cwd=source_root)
    cases = []
    all_matches = [(arm, method) for arm in ARMS for method in METHODS if (arm, method) != ('floating_matched', 'bare')]
    for index, case in enumerate(frozen['problems']):
        task_id = case['id']
        fixed_path = _check_public_case(manifest_file.parent, case)
        output = work / 'comparison' / task_id
        output.mkdir(parents=True, exist_ok=True)
        progress(dict(operation='PUBLIC_HINT_OPTIMIZATION', completed_tasks=len(cases), requested_tasks=16, task=task_id))
        estimate = _public_estimate(fixed_path, output / 'endpoint_estimates.json', protocol['hint'], case['hint_resolution_rad'])
        floating_path = _write_shifted_problem(fixed_path, output / 'floating_public/problem.json', estimate['chosen']['goal'])
        by_arm = {arm: _backend_plan(output / arm, planning, protocol, estimate, arm) for arm in ARMS}
        order = all_matches[index % len(all_matches):] + all_matches[:index % len(all_matches)]
        actual = {arm: {} for arm in ARMS}
        for step, (arm, method) in enumerate(order):
            request = dict(operation='PAIRED_V1_COMPARISON', completed_tasks=len(cases), requested_tasks=16,
                           task=task_id, arm=arm, method=method, completed_stages=len(cases)*len(order) + step,
                           requested_stages=16*len(order))
            progress(request)
            run_folder = output / arm / 'runs' / task_id
            run_folder.mkdir(parents=True, exist_ok=True)
            path = fixed_path if arm == 'fixed' else floating_path
            stage = run_stage(run_folder, path, by_arm[arm], method, seeds, source, invoke=backend_invoke)
            _bill_stage(stage, estimate, arm, protocol['physical_budget'])
            actual[arm][method] = stage
        actual['floating_matched']['bare'] = deepcopy(actual['floating_unbilled']['bare'])
        actual['floating_matched']['bare']['equivalent_shared_run'] = 'floating_unbilled/bare'
        _bill_stage(actual['floating_matched']['bare'], estimate, 'floating_matched', protocol['physical_budget'])
        for arm in ARMS:
            check_pair(actual[arm], by_arm[arm])
        _audit_noise(actual)
        row = dict(case, fixed_problem=str(fixed_path), floating_problem=str(floating_path),
                   floating_problem_sha256=digest(floating_path), arm_order=order,
                   estimate_path=str(output / 'endpoint_estimates.json'), estimate_sha256=digest(output / 'endpoint_estimates.json'),
                   arms=actual)
        atomic_json(output / 'comparison_receipt.json', row)
        cases.append(row)
    return cases


def _gate(row, key, protocol):
    if key == 'strict':
        return row['status'] == 'PLAN_VALID'
    position, rotation = row['terminal_position_mm'], row['terminal_rotation_deg']
    return (position is not None and rotation is not None and position <= 1000.*protocol['pose_envelope_m']
            and rotation <= protocol['pose_envelope_deg'])


def analyze(cases, protocol):
    rng = np.random.default_rng(protocol['paired_bootstrap_seed'])
    resampling = rng.integers(0, len(cases), (protocol['paired_bootstrap_replicates'], len(cases)))
    summary, contrasts = {}, {}
    for arm in ARMS:
        tasks = []
        for case in cases:
            stages = deepcopy(case['arms'][arm])
            for stage in stages.values():
                stage['unit_wall_seconds'] = stage['total_wall_seconds']
                for row in stage['records']:
                    row['validation_elapsed_seconds'] = row['validation_elapsed_with_frontend_seconds']
            tasks.append(dict(stages=stages))
        summary[arm] = {method: method_stats(tasks, method, protocol['wall_checkpoints_seconds']) for method in METHODS}
        for method in METHODS:
            records = [row for task in tasks for row in task['stages'][method]['records']]
            stats = summary[arm][method]
            stats['near_passes'] = sum(_gate(row, 'near', protocol) for row in records)
            stats['total_physical_by_single_candidate'] = {key: distribution(row['single_candidate_total_physics'][key]
                                                                            for row in records) for key in CAP_COUNTERS}
    for arm in ARMS[1:]:
        contrasts[arm] = {}
        for method in METHODS:
            contrasts[arm][method] = {}
            for gate in ('strict', 'near'):
                counts = [np.array([sum(_gate(row, gate, protocol) for row in case['arms'][a][method]['records'])
                                    for case in cases]) for a in (arm, 'fixed')]
                any_pass = [(count > 0).astype(np.int64) for count in counts]
                contrasts[arm][method][gate] = dict(candidate_pass_rate=paired_change(*counts, resampling, len(protocol['candidate_seeds'])),
                                                   task_any_pass_rate=paired_change(*any_pass, resampling, 1))
    estimates = [read_json(case['estimate_path']) for case in cases]
    frontend = dict(fixed_base_position_m=distribution(max(x['fixed']['position_error_m']) for x in estimates),
                    synchronous_fixed_hint_world_position_m=distribution(max(t['position_error_m'] for t in x['hypotheses'][0]['initial']['tips']) for x in estimates),
                    floating_hint_world_position_m=distribution(max(t['position_error_m'] for t in x['chosen']['tips']) for x in estimates),
                    chosen_mode_counts=dict(Counter(x['chosen']['path_type'] for x in estimates)),
                    wall_seconds=distribution(x['wall_seconds'] for x in estimates))
    return dict(schema='ffgd_hint16_analysis_v1', tasks=len(cases), seeds=protocol['candidate_seeds'],
                frontend=frontend, methods=summary, versus_fixed=contrasts)


def size_pilot(cases, protocol):
    traces = [read_json(Path(case['arms']['fixed']['quintic']['run']) / 'planning_result.json') for case in cases]
    measured = [record for trace in traces for record in trace['records'] if record.get('validated')]
    core = [record['optimization_seconds'] for record in measured]
    independent = [record['validation_seconds'] for record in measured]
    if not core or not independent:
        raise ValueError('Hint16 did not preserve usable optimization and independent verification timings')
    estimate_rows = [read_json(case['estimate_path']) for case in cases]
    mode_min, mode_max = protocol['pilot_modes_per_family']
    cores = psutil.cpu_count(logical=False) or os.cpu_count() or 1
    memory = psutil.virtual_memory()
    workers = max(1, min(cores-1, protocol['pilot_worker_upper_bound'], memory.available // (2*1024**3)))
    per_mode = statistics.median(core) + statistics.median(independent)
    per_frontend = statistics.median(x['wall_seconds'] for x in estimate_rows)
    rows = []
    for training, validation in ((1024, 256), (4096, 512)):
        for modes in range(mode_min, mode_max+1):
            for attempts in (1., 1.5, 2.):
                single = (training+validation) * (per_frontend + modes*attempts*per_mode)
                rows.append(dict(train=training, val=validation, modes=modes, attempts_per_accepted_mode=attempts,
                                 single_worker_wall_hours=single/3600, ideal_parallel_wall_hours=single/3600/workers))
    return dict(schema='ffgd_v2_generation_sizing_v1', optimization_seconds=distribution(core),
                independent_validation_seconds=distribution(independent), frontend_seconds_per_family=per_frontend,
                logical_cpus=os.cpu_count(), physical_cores=cores, available_memory_bytes=memory.available,
                proposed_worker_count=workers, estimates=rows,
                speedup_assumption='ideal only; S2 measures observed pool efficiency and acceptance',
                locked_initial=dict(train=1024, val=256, modes=[mode_min, mode_max]),
                conditional_scale=dict(train=4096, val=512, gate='S3 bare prior quality and measured S2 throughput'))


def run_hint16(root, output, campaign, progress):
    torch.set_num_threads(1)
    config_path = root / campaign['s1_config']
    config = read_json(config_path)
    if config['schema'] != 'ffgd_hint16_protocol_v1':
        raise ValueError('Unknown Hint16 protocol')
    generator_path = root / config['generator_preset']
    protocol = dict(read_json(generator_path), **config)
    profile = root / protocol['profile']
    protocol['numerical_profile'] = read_json(profile)
    planning_file = root / protocol['planning_config']
    planning = read_json(planning_file)
    history = campaign['history']
    previous = (root / history['workspace']).resolve()
    checkpoint_file = previous / history['checkpoint']
    check_digest(checkpoint_file, history['checkpoint_sha256'])
    planning.update(checkpoint=str(checkpoint_file), profile=str(profile), call_audit_backend=protocol['call_audit_backend'])
    planning['budget']['seeds'] = config['candidate_seeds']
    work = output.parent / 'work'
    planner_root, planner_source = _planner_snapshot(root, work)
    inputs = dict(config_sha256=digest(config_path), generator_preset_sha256=digest(generator_path),
                  checkpoint_sha256=digest(checkpoint_file), profile_sha256=digest(profile),
                  planning_sha256=digest(planning_file), planner_source_sha256=planner_source,
                  hint_estimator_sha256=digest(root / 'ffgd/v2/hints.py'),
                  runner_sha256=digest(Path(__file__)), freeze_source_sha256=digest(root / 'scripts/ffgd_freeze_joint_pair_test.py'),
                  comparison_helper_sha256=digest(root / 'scripts/ffgd_compare_joint_pairs.py'),
                  test24_sha256=history['holdout_sha256'])
    _replace_file(work / 'inputs.json', inputs)
    manifest, frozen = freeze_hint16(root, work, previous, history['test24'], protocol, inputs, progress)
    cases = compare(work, manifest, frozen, protocol, planning, planner_root, planner_source, progress)
    analysis = analyze(cases, protocol)
    sizing = size_pilot(cases, protocol)
    comparison_file, analysis_file, sizing_file = (output / file for file in ('comparison.json', 'analysis.json', 's2_pilot_sizing.json'))
    atomic_json(comparison_file, dict(inputs=inputs, frozen_manifest_sha256=digest(manifest), cases=cases))
    atomic_json(analysis_file, analysis)
    atomic_json(sizing_file, sizing)
    return dict(status='PASSED', outputs=[analysis_file, comparison_file, sizing_file, manifest],
                budget=dict(tasks=16, seeds=config['candidate_seeds'], unique_candidate_runs=16*11*len(config['candidate_seeds']),
                            per_candidate=protocol['physical_budget']),
                summary='Hint16 固定与浮动提示配对诊断、前端扣减对照和数据生成吞吐测算完成')
