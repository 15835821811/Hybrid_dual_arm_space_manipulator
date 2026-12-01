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
from ffgd.v2.dataset import _anchor_for_slot, _exclude_holdout, _initial_joints, _load_arrays, _worker_init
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
        slot = slot_spec(index, 'TEST', generator)
        slot['second_obstacle'] = index//8 % 3 == 2
        directory = family_root / slot['id']
        _, receipt, attempts = _anchor_for_slot(directory, slot, generator)
        if receipt is None:
            raise ValueError(f'Could not freeze Test96 slot with its preregistered geometry: {slot["id"]}')
        public = directory / 'public' / 'problem.json'
        starts.append(_initial_joints(public))
        rows.append(dict(id=slot['id'], path=str(public.relative_to(work)), sha256=receipt['public_sha256'],
                         initial_state_sha256=receipt['state_sha256'], stratum=slot['profile'], nonstraight=slot['detour'],
                         active_dynamics=slot['active'], dynamics_ratio=receipt['dynamic_ratio'],
                         obstacle_count=1+int(slot['second_obstacle']), primary_obstacle=slot['obstacle'],
                         duration_seconds=read_json(public)['task']['duration'], attempt_count=len(attempts),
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


def _execute_and_replay(folder, stage, execution_config, source_root):
    if stage['selection'] is None:
        return dict(plan_status='NO_VALID_CANDIDATE', execution_status='NOT_RUN_NO_PLAN', replay_status='NOT_RUN_NO_PLAN')
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder / 'closed_loop.json'
    if receipt.is_file():
        value=read_json(receipt)
        if 'execution_sha256' in value:
            check_digest(Path(value['execution_run'])/value['recorded_trace'],value['execution_sha256'])
        return value
    run = Path(stage['run'])
    execution_input = folder / 'execution_receipt.json'
    if execution_input.is_file():
        execution = read_json(execution_input)
    else:
        execution = invoke_cli(folder, 'native_execution', 'execute', '--run', run, '--config', execution_config, cwd=source_root)
        atomic_json(execution_input, execution)
    if execution['run'] is None:
        raise RuntimeError(f'Execution process produced no unit verdict: {folder}')
    path = Path(execution['run'])
    acceptance_file = path/'acceptance.json'
    data_file = next((path/name for name in ('execution.npz','execution_partial.npz') if (path/name).is_file()),None)
    result = read_json(path/'result.json')
    report = read_json(acceptance_file) if acceptance_file.is_file() else result
    row = dict(plan_status='PLAN_VALID', selection=stage['selection'], execution_run=str(path), execution_status=report['status'],
               execution_gates=report.get('gates'), execution_task_errors=report.get('task_errors'),
               replay_status='NOT_RUN_NO_EXECUTION_TRACE')
    if data_file is not None:
        replay_receipt = folder/'replay_receipt.json'
        if replay_receipt.is_file():
            replayed = read_json(replay_receipt)
        else:
            replayed = invoke_cli(folder,'independent_replay','replay','--run',path,cwd=source_root)
            atomic_json(replay_receipt,replayed)
        if replayed['run'] is None:
            raise RuntimeError(f'Independent replay produced no unit verdict: {folder}')
        replay_path = Path(replayed['run'])
        verdict = read_json(replay_path/'result.json')
        row.update(replay_status='REPLAY_VALID' if verdict['passed'] else 'REPLAY_FAILED',
                   replay_run=str(replay_path), replay_report=verdict, recorded_trace=data_file.name,
                   execution_sha256=digest(data_file))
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


def _quality_comparison(cases):
    records = {}
    for name in METHOD_IDENTITIES:
        outputs = [case['arms'][name] for case in cases]
        paired = [(row, v1) for arm in outputs if arm['selection'] is not None
                  for row, v1 in [(arm['records'][arm['selection']], arm['records'][arm['v1_selection']])]]
        values = {}
        if paired:
            for key in paired[0][0]['motion_quality']:
                chosen = np.array([selected['motion_quality'][key] for selected, _ in paired])
                v1 = np.array([prior['motion_quality'][key] for _, prior in paired])
                values[key] = dict(median=float(np.median(chosen)), minimum=float(chosen.min()), maximum=float(chosen.max()),
                                   paired_median_change_against_v1=float(np.median(chosen-v1)))
        records[name] = dict(eligible_tasks=len(paired), metrics=values,
                             different_selected_indices=sum(arm['selection'] != arm['v1_selection'] for arm in outputs
                                                              if arm['selection'] is not None))
    common = [case for case in cases if all(case['arms'][key]['selection'] is not None for key in ('B2','B5'))]
    common_delta = {}
    if common:
        values = lambda key, case: case['arms'][key]['records'][case['arms'][key]['selection']]['motion_quality']
        for name in values('B2', common[0]):
            difference = [values('B5', case)[name] - values('B2', case)[name] for case in common]
            common_delta[name] = dict(mean_difference=float(np.mean(difference)), median_difference=float(np.median(difference)))
    return dict(methods=records, B5_minus_B2_paired_selected=dict(tasks=len(common), metrics=common_delta))


def analyze(cases, config):
    methods = {}
    for key in METHOD_IDENTITIES:
        by_task = [dict(stages=row['arms']) for row in cases]
        stats = method_stats(by_task, key, config['wall_seconds'])
        stats['fixed_physics_curve'] = _physical_curve(cases, key, config['physical_budget'])
        stats['strata'] = {stratum: method_stats([dict(stages=row['arms']) for row in cases if row['stratum'] == stratum],
                                                key, config['wall_seconds']) for stratum in sorted({row['stratum'] for row in cases})}
        nonstraight = [r for case in cases if case['nonstraight'] for r in case['arms'][key]['records']]
        stats['nonstraight_candidates'] = dict(total=len(nonstraight), strict_pass=sum(r['status']=='PLAN_VALID' for r in nonstraight))
        stats['native_execution'] = dict(Counter(case['executions'][key]['execution_status'] for case in cases))
        stats['independent_replay'] = dict(Counter(case['executions'][key]['replay_status'] for case in cases))
        stats['native_failure_gates'] = dict(Counter(gate for case in cases for gate, valid in
                                                  (case['executions'][key].get('execution_gates') or {}).items() if not valid))
        methods[key] = stats
    rng = np.random.default_rng(config['paired_bootstrap_seed'])
    bootstrap = rng.integers(0, len(cases), (config['paired_bootstrap_replicates'], len(cases)))
    passes = lambda name: np.array([sum(row['status']=='PLAN_VALID' for row in case['arms'][name]['records']) for case in cases])
    effects = {}
    for left, right in CONTRASTS:
        a,b = passes(left),passes(right)
        key = f'{left}_minus_{right}'
        effects[key] = paired_change(a, b, bootstrap, len(config['candidate_seeds']))
        effects[key]['task_any_success'] = paired_change((a>0).astype(int), (b>0).astype(int), bootstrap, 1)
        effects[key]['p_value'] = exact_task_sign_test(a-b)
        effects[key]['practical_candidate_difference'] = config['practical_candidate_difference']
    sorted_p = sorted(effects, key=lambda key: effects[key]['p_value'])
    running_max = 0.
    for index, key in enumerate(sorted_p):
        running_max = max(running_max, (len(effects)-index)*effects[key]['p_value'])
        effects[key]['holm_p_value'] = min(1., running_max)
    return dict(schema='ffgd_v2_test96_analysis_v1', methods=methods, primary_paired_contrasts=effects,
                physics_curve_unit='Cumulative charged physics up to the pass over the three paired candidates; deployment uses the same per-candidate caps.',
                quality=_quality_comparison(cases))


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
            executions[key]=_execute_and_replay(folder/key/'closed_loop', arms[key], execution_config, source_root)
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
