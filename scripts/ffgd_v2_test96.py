"""Freeze Test96, compare six methods, and execute/replay all selected plans."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree
import torch

from ffgd.contracts import Candidate
from ffgd.execution import refine_physics, replay, track
from ffgd.execution_acceptance import inspect_actual
from ffgd.orchestration import atomic_json
from ffgd.physics import DifferentiableTree, tensor
from ffgd.propagation import Propagator
from ffgd.v2.dataset import _anchor_for_slot, _exclude_holdout, _initial_joints, _load_arrays, _worker_init, slot_admissions
from ffgd.v2.family_modes import FamilyFactory, slot_spec
from ffgd.v2.history import check_digest, digest, read_json
from ffgd_analyze_joint_pair_test import exact_task_sign_test, method_stats, paired_change
from ffgd_v2_guidance_ablation import NONLEARNED, POST, baseline_plan, paired_initializers, run_budgeted_case, stage_outputs
from ffgd_v2_hint16 import _planner_snapshot, _replace_file
from ffgd_verify_multimodal import invoke_cli


METHOD_IDENTITIES = dict(B0=NONLEARNED[0], B1=NONLEARNED[1], B2=NONLEARNED[2],
                         B3='LEARNED_PRIOR_WITHOUT_GUIDANCE', B4=POST, B5='GUIDED_DIFFUSION')
CONTRASTS = (('B4', 'B2'), ('B5', 'B4'), ('B5', 'B2'))


def _training_start_positions(dataset_file):
    arrays = _load_arrays(dataset_file)
    groups = np.unique(arrays['group'], return_index=True)[1]
    return arrays['initial_q'][groups]


def freeze_test96(work, config, generator, profile, excluded, contract, progress):
    manifest = work / 'test96_holdout.json'
    if manifest.is_file():
        frozen = read_json(manifest)
        if frozen['inputs'] != contract or len(frozen['problems']) != 96:
            raise ValueError('Test96 freeze identity changed')
        return frozen
    family_root = work / 'frozen'
    generator = dict(generator, seed=config['seed'])
    _worker_init(generator, profile, excluded, {}, str(family_root), contract)
    rows = []
    starts = []
    for index in range(4*config['tasks_per_stratum']):
        primary = slot_spec(index, 'TEST', generator)
        primary['second_obstacle'] = index//8 % 3 == 2
        admissions = []
        for slot in slot_admissions(primary, generator):
            directory = family_root / slot['id']
            _, receipt, attempts = _anchor_for_slot(directory, slot, generator)
            admissions.append(dict(id=slot['id'], admitted=receipt is not None, attempts=len(attempts),
                                   ledger=(directory/'offline/task_attempts.json').relative_to(work).as_posix()))
            if receipt is not None:
                break
        if receipt is None:
            raise ValueError(f'Exhausted Test96 admission seeds for the frozen stratum of {primary["id"]}')
        public = directory / 'public' / 'problem.json'
        starts.append(_initial_joints(public))
        rows.append(dict(id=slot['id'], path=str(public.relative_to(work)), sha256=receipt['public_sha256'],
                         initial_state_sha256=receipt['state_sha256'], stratum=slot['profile'], nonstraight=slot['detour'],
                         active_dynamics=slot['active'], dynamics_ratio=receipt['dynamic_ratio'],
                         obstacle_count=1+int(slot['second_obstacle']), primary_obstacle=slot['obstacle'],
                         duration_seconds=read_json(public)['task']['duration'],
                         attempt_count=sum(item['attempts'] for item in admissions), admissions=admissions,
                         native_witness_clearance_m=receipt['validation']['minimum_clearance']))
        progress(dict(operation='FREEZE_TEST96', accepted=len(rows), requested=96))
    strata = Counter((row['stratum'], row['nonstraight']) for row in rows)
    if len(rows) != 96 or len({row['initial_state_sha256'] for row in rows}) != 96 or set(strata.values()) != {12} or len(strata) != 8:
        raise ValueError('Incorrect Test96 stratum counts or repeated state')
    within = float(cKDTree(starts).query(starts,k=2,p=np.inf)[0][:,1].min())
    previous = float(cKDTree(excluded).query(starts,p=np.inf)[0].min())
    if min(within,previous) < generator['minimum_initial_separation_rad']:
        raise ValueError('Test96 has a near-duplicate initial condition')
    frozen = dict(schema='ffgd_v2_test96_holdout_v1', split='TEST', inputs=contract, seeds=config['candidate_seeds'],
                  strata=dict(Counter(row['stratum'] for row in rows)), problems=rows,
                  minimum_separation=dict(within_suite_rad=within,from_prior_and_development_rad=previous))
    atomic_json(manifest, frozen)
    return frozen


def _calibrate_duration(directory, duration, profile, generator, publish):
    receipt = directory / 'receipt.json'
    if receipt.is_file():
        return read_json(receipt)
    factory = FamilyFactory(generator, profile, np.empty((0, 17)))
    slot = dict(slot_spec(0, 'CALIBRATION', generator), active=duration < 6., durations=[duration, duration])
    history = []
    for trial in range(generator['max_task_attempts']):
        rng = np.random.default_rng(np.random.SeedSequence([771691, int(1000*duration), trial]))
        example, cause = factory.propose(slot, rng)
        history.append(dict(attempt=trial, reason=cause))
        if example is not None:
            break
    if example is None:
        raise ValueError(f'Calibration data admission exhausted at {duration} s')
    directory.mkdir(parents=True, exist_ok=True)
    robot, snapshot, task, codec = (example[key] for key in ('robot', 'snapshot', 'task', 'codec'))
    candidate = Candidate(example['control'], duration, 0)
    values = codec.encode(candidate.control)
    tree = DifferentiableTree(robot)
    tree.use_momentum_mass_rows = tree.use_batched_bodyframe_momentum = True
    analytic = Propagator(tree, snapshot)
    n = 64
    with torch.no_grad():
        model = analytic.rollout(codec, tensor(values), n)
    native_q, native_v = analytic.native_rollout(codec, values, n)
    qpos_error = float(np.max(abs(native_q-model['qpos'].numpy())))
    qvel_error = float(np.max(abs(native_v-model['velocity'].numpy())))
    if max(qpos_error,qvel_error) > 1.e-9:
        raise ValueError(f'Model/native propagation discrepancy at {duration} s')
    executions = []
    for substeps in (1, publish['execution_physics_substeps']):
        path = directory / f'physics_{substeps}'
        path.mkdir(exist_ok=True)
        resumed = path / 'calibration_execution.json'
        if resumed.is_file():
            executions.append(read_json(resumed))
            continue
        refined, initial = refine_physics(robot, snapshot, substeps)
        tracking = publish['tracking_profile']
        thresholds = dict(profile, **tracking['thresholds'])
        begin = time.perf_counter()
        bundle, summary = track(refined, initial, candidate, path, thresholds, control_substeps=substeps)
        replay_report = replay(refined, bundle, initial)
        actual = inspect_actual(refined, bundle, summary, task, thresholds, replay_report)
        row = dict(physics_substeps=substeps, execution=summary, acceptance=actual, elapsed_seconds=time.perf_counter()-begin)
        atomic_json(resumed, row)
        executions.append(row)
    row = dict(duration_seconds=duration, scope='INDEPENDENT_NUMERICAL_CALIBRATION', source='SYNTHETIC_REFERENCE',
               preparation_attempts=history, native_qpos_max_difference=qpos_error, native_qvel_max_difference=qvel_error,
               reference_validation=example['report'], executions=executions)
    atomic_json(receipt, row)
    return row


def _trace_path(run):
    return next((run/name for name in ('execution.npz', 'execution_partial.npz') if (run/name).is_file()), None)


def _trace_binding(planning, selected, trace):
    """Bind the recorded controls, initial state and horizon to the selected plan."""
    result = read_json(planning/'planning_result.json')
    record = result['records'][selected]
    if result['status'] != 'PLAN_VALID' or result['selected_index'] != selected or record['status'] != 'PLAN_VALID':
        raise ValueError(f'Execution source was not the selected valid plan: {planning}')
    candidate_file = planning/f'candidate_{selected:03d}'/'candidate.npz'
    with np.load(candidate_file, allow_pickle=False) as arrays:
        candidate = Candidate(arrays['control'], float(arrays['duration']), int(arrays['seed']))
    provenance = read_json(trace.parent/'provenance.json')
    if (Path(provenance['planning_directory']).resolve() != planning.resolve()
            or candidate.identity != record['identity'] or candidate.identity != provenance['candidate_hash']):
        raise ValueError(f'Execution provenance differs from the selected candidate: {trace}')
    with np.load(trace, allow_pickle=False) as bundle, np.load(planning/'initial_state.npz', allow_pickle=False) as initial:
        np.testing.assert_array_equal(bundle['control_points'], candidate.control)
        np.testing.assert_array_equal(bundle['initial_state'], initial['state'])
        if (float(bundle['duration']) != candidate.duration or int(bundle['mask']) != int(initial['mask'])
                or str(initial['model_hash']) != provenance['planning_model_hash']
                or int(bundle['control_substeps']) != provenance['physics_substeps']
                or float(bundle['physics_dt']) != provenance['physics_dt']):
            raise ValueError(f'Trace boundary or native time basis differs from its provenance: {trace}')
        steps = len(bundle['ctrl'])
        if len(bundle['states']) != steps+1:
            raise ValueError(f'Trace state and applied-input lengths differ: {trace}')
    dt = provenance['physics_dt']
    planned = int(round(candidate.duration/dt))
    if abs(planned*dt-candidate.duration) > 1e-10 or not 0 <= steps <= planned:
        raise ValueError(f'Trace exceeds or does not align with the selected horizon: {trace}')
    return dict(selected_candidate_hash=candidate.identity, steps=steps, planned_steps=planned)


def _terminated_execution_trace(runtime, planning):
    attempt = runtime/'execution'
    command = read_json(attempt/'terminal_failure.json')['command']
    runs = []
    for manifest in sorted((attempt/'runs').glob('*/manifest.json')):
        if read_json(manifest)['command'] == command and Path(command[command.index('--run')+1]).resolve() == planning.resolve():
            if _trace_path(manifest.parent) is not None:
                runs.append(manifest.parent)
    if len(runs) > 1:
        raise ValueError(f'Several terminated executions recorded traces for one request: {attempt}')
    return runs[0] if runs else None


def _committed_resource_error(run):
    failure = run/'error.txt'
    if failure.is_file():
        error = failure.read_text(encoding='utf-8').strip().splitlines()
        if error and error[-1] in ('RuntimeError: RESOURCE_WALL_BUDGET_EXHAUSTED',
                                   'RuntimeError: RESOURCE_MEMORY_BUDGET_EXHAUSTED'):
            return error[-1].removeprefix('RuntimeError: ')
    return None


def _check_replay_source_digest(report, execution_sha256, result_file, *, allow_legacy=False):
    if 'source_sha256' not in report:
        if allow_legacy:
            return
        raise ValueError(f'Independent replay lacks its consumed trace digest: {result_file}')
    if execution_sha256 is None or report['source_sha256'] != execution_sha256:
        raise ValueError(f'Independent replay consumed different trace bytes: {result_file}')


def _execute_and_replay(folder, stage, execution_config, source_root, *, runtime_root=None, allow_legacy_replay_without_digest=False):
    if stage['selection'] is None:
        return dict(plan_status='NO_VALID_CANDIDATE', execution_status='NOT_RUN_NO_PLAN', replay_status='NOT_RUN_NO_PLAN')
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / 'closed_loop.json'
    if receipt.is_file():
        value=read_json(receipt)
        if 'execution_sha256' in value:
            check_digest(Path(value['execution_run'])/value['recorded_trace'],value['execution_sha256'])
        if value['replay_status'] in ('REPLAY_VALID','REPLAY_PARTIAL_MATCH','REPLAY_FAILED'):
            result_file = Path(value['replay_run'])/'result.json'
            report = read_json(result_file)
            if report != value['replay_report']:
                raise ValueError(f'Cached independent replay differs from the original receipt: {result_file}')
            _check_replay_source_digest(report,value.get('execution_sha256'),result_file,
                                        allow_legacy=allow_legacy_replay_without_digest)
        return value
    run = Path(stage['run'])
    execution_input = folder / 'execution_receipt.json'
    if execution_input.is_file():
        execution = read_json(execution_input)
    else:
        isolation = dict(runtime=runtime_root/'execution', timeout=975) if runtime_root is not None else {}
        execution = invoke_cli(folder, 'native_execution', 'execute', '--run', run, '--config', execution_config,
                               cwd=source_root, **isolation)
        atomic_json(execution_input, execution)
    row = dict(plan_status='PLAN_VALID', selection=stage['selection'], replay_status='NOT_RUN_NO_EXECUTION_TRACE')
    if execution['run'] is None:
        if runtime_root is None or execution['exit_code'] & 0xFFFFFFFF not in (0xC0000005, 124):
            raise RuntimeError(f'Execution process produced no unit verdict: {folder}')
        row.update(execution_status='NATIVE_PROCESS_FAILED', execution_process_failure=execution)
        path = _terminated_execution_trace(runtime_root, run)
    else:
        path = Path(execution['run'])
    if path is None:
        atomic_json(receipt, row)
        return row
    row['execution_run'] = str(path)
    data_file = _trace_path(path)
    result_file = path/'result.json'
    summary = {}
    if result_file.is_file() and execution['run'] is not None:
        result = read_json(result_file)
        acceptance_file = path/'acceptance.json'
        report = read_json(acceptance_file) if acceptance_file.is_file() else result
        summary = result.get('execution', {})
        row.update(execution_status=report['status'], execution_gates=report.get('gates'),
                   execution_task_errors=report.get('task_errors'))
    elif execution['run'] is not None:
        resource_error = _committed_resource_error(path) if runtime_root is not None else None
        if resource_error is None:
            raise FileNotFoundError(result_file)
        if (path/'execution.json').is_file():
            summary = read_json(path/'execution.json')
        row.update(execution_status='INCOMPLETE_BUDGET', execution_resource_error=resource_error)
    planned_steps = summary.get('planned_steps', 0)
    completed_steps = summary.get('actual_steps')
    if runtime_root is not None and data_file is not None:
        binding = _trace_binding(run, stage['selection'], data_file)
        if summary and (completed_steps != binding['steps'] or planned_steps != binding['planned_steps']):
            raise ValueError(f'Execution verdict and trace lengths differ: {path}')
        planned_steps, completed_steps = binding['planned_steps'], binding['steps']
        row['selected_candidate_hash'] = binding['selected_candidate_hash']
    full_trace = bool(data_file is not None and data_file.name == 'execution.npz'
                      and planned_steps > 0 and completed_steps == planned_steps)
    if row['execution_status'] == 'EXECUTION_VALID' and not full_trace:
        raise ValueError(f'Valid execution is missing its complete input trace: {path}')
    row.update(native_status=summary.get('status'), execution_steps=completed_steps, planned_steps=planned_steps)
    if data_file is not None:
        row.update(recorded_trace=data_file.name, execution_sha256=digest(data_file))
        if runtime_root is not None and completed_steps == 0:
            row['replay_status'] = 'NOT_RUN_NO_RECORDED_INPUT'
            atomic_json(receipt, row)
            return row
        replay_receipt = folder/'replay_receipt.json'
        if replay_receipt.is_file():
            replayed = read_json(replay_receipt)
        else:
            isolation = dict(runtime=runtime_root/'replay', timeout=675) if runtime_root is not None else {}
            replayed = invoke_cli(folder, 'independent_replay', 'replay', '--run', path, cwd=source_root, **isolation)
            atomic_json(replay_receipt,replayed)
        if replayed['run'] is None:
            if runtime_root is not None and replayed['exit_code'] & 0xFFFFFFFF in (0xC0000005, 124):
                row.update(replay_status='REPLAY_PROCESS_FAILED', replay_process_failure=replayed)
                atomic_json(receipt, row)
                return row
            raise RuntimeError(f'Independent replay produced no unit verdict: {folder}')
        replay_path = Path(replayed['run'])
        replay_result = replay_path/'result.json'
        if runtime_root is not None and not replay_result.is_file():
            resource_error = _committed_resource_error(replay_path)
            if resource_error is None:
                raise FileNotFoundError(replay_result)
            row.update(replay_status='REPLAY_INCOMPLETE_BUDGET', replay_run=str(replay_path),
                       replay_resource_error=resource_error)
            atomic_json(receipt, row)
            return row
        verdict = read_json(replay_result)
        if (verdict['source_file'] != data_file.name
                or (runtime_root is not None and Path(verdict['source']).resolve() != path.resolve())):
            raise ValueError(f'Independent replay used a different trace: {replay_path}')
        _check_replay_source_digest(verdict,row['execution_sha256'],replay_result,
                                    allow_legacy=allow_legacy_replay_without_digest)
        check_digest(data_file, row['execution_sha256'])
        replay_status = 'REPLAY_FAILED'
        if verdict['passed']:
            replay_status = 'REPLAY_VALID' if full_trace else 'REPLAY_PARTIAL_MATCH'
        row.update(replay_status=replay_status, replay_run=str(replay_path), replay_report=verdict)
    atomic_json(receipt, row)
    return row


def _physical_curve(cases, name, cap):
    """Success by cumulative charges over the preregistered candidates in order."""
    dimensions = ('gradient_evaluations', 'local_metric_refreshes', 'energy_evaluations')
    paths = []
    for case in cases:
        spent = np.zeros(len(dimensions), dtype=int)
        path = []
        for row in case['arms'][name]['records']:
            spent = spent + [row['accounting'][key] for key in dimensions]
            if row['status'] == 'PLAN_VALID':
                path.append(spent.copy())
        paths.append(path)
    rows = []
    for multiplier in (.5, 1., 1.5, 2., 2.5, 3.):
        limit = np.array([int(cap[name]*multiplier) for name in dimensions])
        counts = [sum(bool(np.all(value <= limit)) for value in path) for path in paths]
        rows.append(dict(limit=dict(zip(dimensions, limit.tolist())), candidate_passes=sum(counts),
                         tasks_passed=sum(count > 0 for count in counts)))
    return rows


def _quality_comparison(cases, rng, replicates):
    records = {}
    for name in METHOD_IDENTITIES:
        outputs = [case['arms'][name] for case in cases]
        paired = [(row, v1) for arm in outputs if arm['selection'] is not None
                  for row, v1 in [(arm['records'][arm['selection']], arm['records'][arm['v1_selection']])]]
        values = {}
        if paired:
            for key in paired[0][0]['motion_quality']:
                available = [(selected['motion_quality'][key],prior['motion_quality'][key]) for selected,prior in paired
                             if selected['motion_quality'][key] is not None and prior['motion_quality'][key] is not None]
                if not available:
                    continue
                chosen, v1 = np.asarray(available).T
                values[key] = dict(median=float(np.median(chosen)), minimum=float(chosen.min()), maximum=float(chosen.max()),
                                   tasks=len(available),
                                   paired_median_change_against_v1=float(np.median(chosen-v1)))
        records[name] = dict(eligible_tasks=len(paired), metrics=values,
                             different_selected_indices=sum(arm['selection'] != arm['v1_selection'] for arm in outputs
                                                              if arm['selection'] is not None))
    common = [case for case in cases if all(case['arms'][key]['selection'] is not None for key in ('B2','B5'))]
    common_delta = {}
    if common:
        def selected(case, method):
            arm = case['arms'][method]
            row = arm['records'][arm['selection']]
            return dict(row['motion_quality'], weighted_score=row['motion_quality_score'])

        b5, b2 = [[selected(case, method) for case in common] for method in ('B5','B2')]
        for name in b2[0]:
            paired = [(a[name],b[name]) for a,b in zip(b5,b2) if a[name] is not None and b[name] is not None]
            if not paired:
                continue
            left,right = np.asarray(paired).T
            draws = rng.integers(0,len(paired),(replicates,len(paired)))
            lower = 'clearance' not in name
            common_delta[name] = dict(paired_change(left, right, draws, 1, lower_is_better=lower),
                                      median_difference=float(np.median(left-right)),
                                      tasks=len(paired),
                                      preferred_direction='lower' if lower else 'higher')
    return dict(methods=records, B5_minus_B2_paired_selected=dict(tasks=len(common), metrics=common_delta))


def _terminal_coverage(records, config):
    cutoff_p, cutoff_r = config['near_position_mm'], config['near_rotation_deg']
    outcomes = Counter()
    unavailable = Counter()
    for row in records:
        position, rotation = row['terminal_position_mm'], row['terminal_rotation_deg']
        if position is None or rotation is None:
            outcomes['unmeasured_pose'] += 1
            unavailable[row['status']] += 1
        elif position > cutoff_p and rotation > cutoff_r:
            outcomes['position_and_orientation'] += 1
        elif position > cutoff_p:
            outcomes['position_only'] += 1
        elif rotation > cutoff_r:
            outcomes['orientation_only'] += 1
        else:
            outcomes['near'] += 1
    return dict(candidates=len(records), near=outcomes['near'], rate=outcomes['near']/len(records),
                position_envelope_mm=cutoff_p, orientation_envelope_deg=cutoff_r, outcomes=dict(outcomes),
                unmeasured_candidate_statuses=dict(unavailable))


def _leading_gates(records):
    return dict(Counter(gate for row in records if row['status'] != 'PLAN_VALID'
                        for gate in row['failures'] or [row['status']]))


def _research_targets(methods, effects, quality, config):
    proposed = config['research_targets']
    bare, guided = methods['B3'], methods['B5']
    subset = guided['nonstraight_candidates']

    def rate(hits, count, target):
        return dict(hits=hits, count=count, observed=hits/count, target=target,
                    status='MET' if hits/count >= target else 'BELOW_TARGET')

    targets = {
        'bare_approximate_pose_rate': rate(bare['approximate_pose']['near'], bare['candidates'],
                                          proposed['bare_approximate_pose_rate']),
        'strict_candidate_rate': rate(guided['candidate_passes'], guided['candidates'], proposed['strict_candidate_rate']),
        'task_any_strict_rate': rate(guided['tasks_passed'], guided['tasks'], proposed['task_any_strict_rate']),
        'nonstraight_candidate_rate': rate(subset['strict_pass'], subset['total'], proposed['nonstraight_candidate_rate']),
    }
    for name in ('B4_minus_B2', 'B5_minus_B4'):
        estimate = effects[name]
        target = estimate['practical_candidate_difference']
        targets[name] = dict(observed=estimate['difference'], ci95=estimate['ci95'], target=target,
                             holm_p_value=estimate['holm_p_value'],
                             status='MET' if estimate['difference'] >= target else 'BELOW_TARGET')
    motion = quality['B5_minus_B2_paired_selected']
    score = motion['metrics'].get('weighted_score')
    status = 'UNOBSERVED'
    if score is not None:
        low, high = score['ci95']
        status = 'IMPROVED' if high < 0. else ('WORSE' if low > 0. else 'INCONCLUSIVE')
    targets['motion_quality_B5_minus_B2'] = dict(tasks=motion['tasks'], effect=score, status=status)
    return targets


def analyze(cases, config, *, registered_protocol=False):
    methods = {}
    by_task = [dict(stages=row['arms']) for row in cases]
    for key in METHOD_IDENTITIES:
        stats = method_stats(by_task, key, config['wall_seconds'])
        records = [r for case in cases for r in case['arms'][key]['records']]
        stats['approximate_pose'] = _terminal_coverage(records, config)
        stats['failure_entries'] = _leading_gates(records)
        stats['failed_task_candidate_failure_entries'] = _leading_gates([
            row for case in cases if case['arms'][key]['selection'] is None for row in case['arms'][key]['records']
        ])
        stats['fixed_physics_curve'] = _physical_curve(cases, key, config['physical_budget'])
        stats['strata'] = {stratum: method_stats([dict(stages=row['arms']) for row in cases if row['stratum'] == stratum],
                                                key, config['wall_seconds']) for stratum in sorted({row['stratum'] for row in cases})}
        nonstraight = [r for case in cases if case['nonstraight'] for r in case['arms'][key]['records']]
        stats['nonstraight_candidates'] = dict(total=len(nonstraight), strict_pass=sum(r['status']=='PLAN_VALID' for r in nonstraight),
                                              failure_entries=_leading_gates(nonstraight))
        if all('executions' in case for case in cases):
            stats['native_execution'] = dict(Counter(case['executions'][key]['execution_status'] for case in cases))
            stats['independent_replay'] = dict(Counter(case['executions'][key]['replay_status'] for case in cases))
            stats['native_failure_gates'] = dict(Counter(gate for case in cases for gate, valid in
                                                      (case['executions'][key].get('execution_gates') or {}).items() if not valid))
        methods[key] = stats
    rng = np.random.default_rng(config['paired_bootstrap_seed'])
    replicates = config['paired_bootstrap_replicates']
    if registered_protocol:
        strata = sorted({case['stratum'] for case in cases})
        groups = [[i for i,case in enumerate(cases) if case['stratum']==layer] for layer in strata]
        bootstrap = np.concatenate([rng.choice(indices,(replicates,len(indices))) for indices in groups],axis=1)
    else:
        bootstrap = rng.integers(0, len(cases), (replicates, len(cases)))
    passes = lambda name: np.array([sum(row['status']=='PLAN_VALID' for row in case['arms'][name]['records']) for case in cases])
    effects = {}
    for left, right in CONTRASTS:
        a,b = passes(left),passes(right)
        key = f'{left}_minus_{right}'
        effects[key] = paired_change(a, b, bootstrap, len(config['candidate_seeds']))
        effects[key]['task_any_success'] = paired_change((a>0).astype(int), (b>0).astype(int), bootstrap, 1)
        effects[key]['p_value'] = exact_task_sign_test(a-b)
        effects[key]['practical_candidate_difference'] = config['practical_candidate_difference']
    primary = ('B4_minus_B2','B5_minus_B4') if registered_protocol else tuple(effects)
    sorted_p = sorted(primary, key=lambda key: effects[key]['p_value'])
    running_max = 0.
    for index, key in enumerate(sorted_p):
        running_max = max(running_max, (len(primary)-index)*effects[key]['p_value'])
        effects[key]['holm_p_value'] = min(1., running_max)
        if registered_protocol:
            finding = effects[key]
            finding['meets_joint_advantage_criterion'] = (finding['difference'] >= config['practical_candidate_difference']
                                                          and finding['ci95'][0] > 0. and finding['holm_p_value'] < .05)
    quality = _quality_comparison(cases, rng, config['paired_bootstrap_replicates'])
    return dict(schema='ffgd_v2_test96_analysis_v1', methods=methods, primary_paired_contrasts=effects,
                physics_curve_unit='Cumulative charged physics up to the pass over the three paired candidates; deployment uses the same per-candidate caps.',
                quality=quality, research_targets=_research_targets(methods, effects, quality, config))


def run_test96(root, output, campaign, progress):
    torch.set_num_threads(1)
    config_file = root / 'configs/ffgd/v2/test96.json'
    config = read_json(config_file)
    state = read_json(output.parent.parent/'campaign_state.json')
    frozen_plan = stage_outputs(state,'S4')['selected_plan.json']
    heldout16 = stage_outputs(state,'S1')['holdout_manifest.json']
    test24 = root / campaign['history']['test24'] / 'frozen_v1/holdout_manifest.json'
    pilot_artifacts = stage_outputs(state,'S2')
    pilot = read_json(pilot_artifacts['dataset_manifest.json'])
    generator_file = root / 'configs/ffgd/v2/families.json'
    generator = read_json(generator_file)
    thresholds = root / 'configs/ffgd/execution_tracking_profile_v1.json'
    plan = read_json(frozen_plan)
    if plan['total_physical_budget'] != config['physical_budget']:
        raise ValueError('Test96 physical caps differ from frozen guidance development')
    plan['budget']['seeds'] = config['candidate_seeds']
    weights = read_json(stage_outputs(state,'S3')['selected_prior.json'])
    check_digest(weights['checkpoint'], weights['checkpoint_sha256'])
    if plan['checkpoint'] != weights['checkpoint']:
        raise ValueError('Test96 prior differs from the preregistered selected prior')
    plan['public_endpoint_parameters'] = pilot['hint_parameters']
    data_path = Path(weights.get('final_dataset_path', pilot_artifacts['prior.npz']))
    excluded = np.vstack((_training_start_positions(data_path), np.asarray(_exclude_holdout(test24)+_exclude_holdout(heldout16))))
    profile = read_json(plan['profile'])
    work = output.parent / 'work'
    work.mkdir(parents=True, exist_ok=True)
    inputs = dict(config_sha256=digest(config_file), frozen_planning_sha256=digest(frozen_plan),
                  generation_sha256=digest(generator_file), test24_sha256=digest(test24), hint16_sha256=digest(heldout16),
                  training_data_sha256=digest(data_path), selected_weights_sha256=weights['checkpoint_sha256'],
                  numerical_profile_sha256=digest(plan['profile']), tracking_profile_sha256=digest(thresholds),
                  runner_sha256=digest(Path(__file__)))
    _replace_file(work / 'inputs.json', inputs)
    calibration = []
    calibrated = dict(config, tracking_profile=read_json(thresholds))
    for duration in config['numerical_calibration_durations_s']:
        progress(dict(operation='CALIBRATE_EXECUTION_RANGE', duration=duration, completed=len(calibration),
                      target=len(config['numerical_calibration_durations_s'])))
        calibration.append(_calibrate_duration(work/'calibration'/f'{duration:.1f}s', duration, profile, generator, calibrated))
    calibration_file=output/'numerical_calibration.json'
    atomic_json(calibration_file, dict(profile=profile, tracking_thresholds=calibrated['tracking_profile'], cases=calibration))
    holdout = freeze_test96(work, config, generator, profile, excluded, inputs, progress)
    source_root, source = _planner_snapshot(root, work)
    execution_config=work/'native_execution.json'
    _replace_file(execution_config, dict(physics_substeps=config['execution_physics_substeps']))
    candidates = []
    for index, problem in enumerate(holdout['problems']):
        folder=work/'tasks'/problem['id']
        task=work/problem['path']
        check_digest(task, problem['sha256'])
        check_digest(task.parent/'initial_state.npz', problem['initial_state_sha256'])
        if read_json(task)['split'] != 'TEST':
            raise ValueError('Test96 runner requires a frozen TEST split')
        keys=tuple(METHOD_IDENTITIES)
        order=keys[index % len(keys):]+keys[:index % len(keys)]
        arms, executions = {}, {}
        for key in order:
            progress(dict(operation='RUN_TEST96', complete=index, tasks=96, method=key, task=problem['id']))
            arm_plan=baseline_plan(plan,key=='B3')
            arms[key]=run_budgeted_case(folder/key, task, METHOD_IDENTITIES[key], arm_plan, source_root, source)
        paired_initializers(arms,'B3','B4')
        if len({(stage['scene_hash'],stage['initial_state_hash']) for stage in arms.values()}) != 1:
            raise ValueError('Formal Test96 methods did not share the same physical task')
        for key in order:
            progress(dict(operation='EXECUTE_AND_REPLAY', complete=index, tasks=96, method=key, task=problem['id']))
            executions[key]=_execute_and_replay(folder/key/'closed_loop', arms[key], execution_config, source_root,
                                                allow_legacy_replay_without_digest=True)
        row=dict(problem, arms=arms, executions=executions, order=order)
        atomic_json(folder/'task_receipt.json',row)
        candidates.append(row)
    count=sum(len(arm['records']) for case in candidates for arm in case['arms'].values())
    if count != 1728:
        raise ValueError('Formal Test96 denominator must include all 1,728 candidate samples')
    results=output/'comparison.json'
    atomic_json(results,dict(inputs=inputs, cases=candidates, source_sha256=source))
    report=output/'analysis.json'
    atomic_json(report,dict(analyze(candidates,config),comparison_sha256=digest(results)))
    return dict(status='PASSED',outputs=[report,results,work/'test96_holdout.json',calibration_file,execution_config],
                budget=dict(candidates=count, tasks=96, total_physics_per_candidate=config['physical_budget']),
                summary='96 个冻结任务、六组同预算对照及所有入选轨迹的原生执行与独立重放完成')
