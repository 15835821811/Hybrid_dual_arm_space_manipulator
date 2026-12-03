"""Execute the registered six-method Test96 study with frozen public tasks."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from hashlib import sha256
import multiprocessing as mp
from pathlib import Path
from statistics import mean

from filelock import FileLock
import numpy as np
import psutil
import torch

from ..contracts import Candidate
from ..diffusion import SamplingBudget, sampling_schedule
from ..problem_io import load_problem
from ..validation import input_identity
from .campaign import ProcessFailure, done
from .dataset import _exclude_holdout, _initial_joints
from .history import check_digest, digest, read_json
from .spec_dataset import _dataset_files, _write_frozen
from .spec_guidance import reference_receipt


_TEST96_GENERATOR_SOURCES = (
    'scripts/ffgd_v2_test96.py',
    'ffgd/v2/dataset.py',
    'ffgd/v2/family_modes.py',
    'ffgd/v2/family_geometry.py',
    'ffgd/v2/hints.py',
    'ffgd/api.py',
    'ffgd/contracts.py',
    'ffgd/data.py',
    'ffgd/geometry.py',
    'ffgd/physics.py',
    'ffgd/problem_io.py',
    'ffgd/propagation.py',
    'ffgd/robot.py',
    'ffgd/temporal.py',
    'ffgd/trajectory.py',
    'ffgd/validation.py',
    'model_test/robot_model_spec_v5.py',
)


def _study(work):
    directory = work.output/'benchmarks/test96'
    config_file = work.root/work.config['test96_config']
    freeze_file = work.output/'ablations/freeze_manifest.json'
    freeze = read_json(freeze_file)
    check_digest(config_file,freeze['test96_config_sha256'])
    protocol = read_json(config_file)
    backend = work.output/'ablations/guidance/source'
    from ffgd_compare_joint_pairs import source_digest
    if source_digest(backend) != freeze['head_sha256']:
        raise ValueError('The frozen Test96 planner source has changed')
    plan = dict(freeze['configuration'])
    plan['budget'] = dict(plan['budget'],seeds=protocol['candidate_seeds'])
    check_digest(plan['checkpoint'],freeze['weights_sha256'])
    check_digest(plan['profile'],freeze['numerical_profile_sha256'])
    check_digest(work.output/'ablations/physics_calibration.json',freeze['physics_calibration_sha256'])
    check_digest(work.output/'ablations/guidance/protocol.json',freeze['development_protocol_sha256'])
    policy = work.output/'diagnostics/endpoint_decision.json'
    check_digest(policy,freeze['hint_policy_sha256'])
    return directory,protocol,freeze_file,freeze,plan,backend,read_json(policy)


def _execution_resources(plan):
    cpu_threads=plan['budget'].get('cpu_threads',1)
    physical=psutil.cpu_count(logical=False) or psutil.cpu_count() or 1
    available=psutil.virtual_memory().available
    gib=1024**3
    workers=min(4,max(1,(physical-2)//cpu_threads),max(1,(available-2*gib)//(2*gib)))
    return dict(task_workers=workers,cpu_threads_per_method=cpu_threads,physical_cpus=physical,
                available_memory_bytes=available,methods_serial_per_task=True,isolated_cli_runtime_per_attempt=True)


def _test96_witness_identity(public, row, snapshot, task, *, expected=None):
    offline = public.parent.parent/'offline'
    receipt, archive = offline/'anchor.json', offline/'anchor.npz'
    identity = dict(task=row['id'],private_identity_sha256=digest(receipt),anchor_sha256=digest(archive))
    if expected is not None and expected != identity:
        raise ValueError(f'Private Test96 witness differs from the original frozen identity: {public}')
    anchor = read_json(receipt)
    if (anchor['anchor_sha256'] != identity['anchor_sha256'] or anchor['public_sha256'] != row['sha256']
            or anchor['state_sha256'] != row['initial_state_sha256']):
        raise ValueError(f'Private Test96 witness refers to a different trajectory or public input: {public}')
    with np.load(archive,allow_pickle=False) as arrays:
        candidate = Candidate(arrays['control'],task.duration,0)
    report = anchor['validation']
    if (report['status'] != 'PLAN_VALID' or not report['input_unchanged'] or not report['gates']
            or not all(report['gates'].values()) or report['input_hash'] != input_identity(candidate,snapshot,task)
            or report['output_candidate_hash'] != candidate.identity):
        raise ValueError(f'Frozen Test96 task lacks a strict witness bound to its public contract: {public}')
    return identity


def freeze_suite(work):
    from ffgd_v2_test96 import freeze_test96, _training_start_positions

    torch.set_num_threads(1)
    directory,config,freeze_file,freeze,plan,_,_ = _study(work)
    folder = directory/'frozen'
    dataset,labels = _dataset_files(work.output/'datasets')
    hint16=work.output/'diagnostics/hint16/manifest.json'
    test24=work.root/work.config['history']['test24']/'frozen_v1/holdout_manifest.json'
    smoke=work.output/'datasets/task_family_smoke/manifest.json'
    smoke_starts=[_initial_joints(Path(row['path']).parent/'public/problem.json') for row in read_json(smoke)['families'] if row['kept']]
    excluded=np.vstack((_training_start_positions(labels),np.asarray(_exclude_holdout(hint16)+_exclude_holdout(test24)+smoke_starts)))
    generator_file=work.root/work.config['dataset_config']
    generator=dict(read_json(generator_file),stationary_start=True,
                   durations_seconds=dict(short=[4.5,5.5],standard=[10.,14.]))
    profile=read_json(plan['profile'])
    inputs=dict(frozen_plan_sha256=digest(freeze_file),training_sha256=dataset['data_hash'],
                hint16_sha256=digest(hint16),test24_sha256=digest(test24),smoke_sha256=digest(smoke),
                numerical_profile_sha256=digest(plan['profile']),generator_file_sha256=digest(generator_file),
                generator_source_sha256={name: digest(work.root/name) for name in _TEST96_GENERATOR_SOURCES},
                checkpoint_sha256=freeze['weights_sha256'],configuration=generator,seed=config['seed'],
                code_sha256=freeze['head_sha256'],candidate_seeds=config['candidate_seeds'])
    protocol=folder/'protocol.json'
    resources=read_json(protocol)['execution_resources'] if protocol.is_file() else _execution_resources(plan)
    _write_frozen(protocol,dict(inputs=inputs,hard_tolerances=profile,physical_budget=config['physical_budget'],
                               inference=freeze['inference'],expected_requests=1728,execution_resources=resources))
    holdout=freeze_test96(folder,config,generator,profile,excluded,inputs,work.progress)
    witness_index=[]
    budget_tasks=[]
    by_layer=Counter()
    for row in holdout['problems']:
        public=folder/row['path']
        check_digest(public,row['sha256'])
        _,snapshot,task,problem=load_problem(public)
        check_digest(public.parent/problem['initial']['snapshot_file'],row['initial_state_sha256'])
        if problem['split']!='TEST' or 'nominal_joint_goal' in problem['task']:
            raise ValueError('Formal public task carries an undeclared terminal hint')
        witness_index.append(_test96_witness_identity(public,row,snapshot,task))
        if by_layer[row['stratum']] < 4:
            budget_tasks.append(row['id'])
            by_layer[row['stratum']]+=1
    manifest=folder/'manifest.json'
    _write_frozen(manifest,dict(holdout,full_witness_validation_count=len(witness_index),witness_index=witness_index))
    budget=work.output/'benchmarks/budget/manifest.json'
    _write_frozen(budget,dict(source_sha256=digest(manifest),tasks=budget_tasks,stratum_counts=dict(by_layer),
                              candidate_seeds=config['candidate_seeds'],update_budgets=[6,12,24],energy_caps=[18,36,72]))
    return done([manifest,folder/'protocol.json',budget], '冻结 96 个独立任务、1,728 条请求和预登记多预算子集')


def _evaluate_suite_task(output, directory, case, methods, plan, backend, source, policy, progress=None, *, updates=12):
    from ffgd_v2_guidance_ablation import baseline_plan, paired_initializers, run_budgeted_case

    origin=output/'benchmarks/test96'
    task_file=origin/'frozen'/case['path']
    check_digest(task_file,case['sha256'])
    check_digest(task_file.parent/'initial_state.npz',case['initial_state_sha256'])
    cache=origin/'references'/f"{case['id']}.json"
    reference_receipt(task_file,cache,policy)
    refs=dict(path=str(cache),sha256=digest(cache))
    stages={}
    for name,method in methods.items():
        folder=directory/case['id']/name
        trial=baseline_plan(plan,name=='B3')
        trial['budget']['sampling']['guide_steps']=0 if name=='B3' else updates
        trial['total_physical_budget']=dict(gradient_evaluations=updates,local_metric_refreshes=updates,energy_evaluations=3*updates)
        trial.update(public_hint_receipt=dict(refs,strategy='H0' if name in ('B0','B1') else 'PRIMARY'),
                     detailed_diagnostics=False)
        if progress is not None:
            progress(case['id'],name,False)
        identity=sha256(folder.relative_to(output).as_posix().encode('utf-8')).hexdigest()[:20]
        stages[name]=run_budgeted_case(folder,task_file,method,trial,backend,source,runtime_root=output/'cli_runtime'/identity)
        receipt=folder/'verified_stage.json'
        _write_frozen(receipt,stages[name])
        if progress is not None:
            progress(case['id'],name,True)
    if {'B3','B4'}.issubset(stages):
        paired_initializers(stages,'B3','B4')
    gate_keys=('initial_state_hash','scene_hash')
    actual=[stage for stage in stages.values() if stage['run'] is not None]
    origins={stages[key]['public_reference_origin_sha256'] for key in ('B2','B3','B4','B5') if key in stages and stages[key]['run'] is not None}
    if len({tuple(stage[key] for key in gate_keys) for stage in actual})>1 or len(origins)>1:
        raise ValueError(f'Formal task or shared public reference differed across methods: {case["id"]}')
    return dict(case,arms=stages,order=list(methods),reference_sha256=digest(cache))


def _run_suite_request(output,directory,case,methods,plan,backend,source,policy,updates):
    torch.set_num_threads(1)
    task_directory = directory/case['id']
    task_directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(task_directory/'task.lock')):
        result = _evaluate_suite_task(output,directory,case,methods,plan,backend,source,policy,updates=updates)
        _write_frozen(task_directory/'verified_task.json',result)
    return result


def _parallel_suite(work,directory,requests,plan,backend,source,policy,resources,*,updates=12):
    if plan['budget'].get('cpu_threads',1)!=resources['cpu_threads_per_method']:
        raise ValueError('The planning CPU budget differs from the frozen task-worker policy')
    target=len(requests)
    requests_by_id={case['id']:(case,methods) for case,methods in requests}
    complete_groups=set()
    last_progress=None
    remaining=iter(requests)
    results={}

    def publish(pending):
        nonlocal last_progress
        for case_id,(_,methods) in requests_by_id.items():
            for name in methods:
                if (case_id,name) not in complete_groups and (directory/case_id/name/'verified_stage.json').is_file():
                    complete_groups.add((case_id,name))
        progress=dict(operation='REGISTERED_TEST96' if updates==12 else 'MULTI_BUDGET_SUBSET',
                      gradient_updates=updates,active_tasks=sorted(pending.values()),
                      requested_tasks=target,completed_tasks=len(results),task_workers=resources['task_workers'],
                      completed_candidates=len(complete_groups)*len(plan['budget']['seeds']),
                      requested_candidates=sum(len(methods) for _,methods in requests)*len(plan['budget']['seeds']),
                      completed_method_tasks=len(complete_groups))
        if progress!=last_progress:
            work.progress(progress)
            last_progress=progress

    with ProcessPoolExecutor(max_workers=resources['task_workers'],mp_context=mp.get_context('spawn')) as pool:
        pending={}

        def submit_next():
            try:
                case,methods=next(remaining)
            except StopIteration:
                return
            future=pool.submit(_run_suite_request,work.output,directory,case,methods,plan,backend,source,policy,updates)
            pending[future]=case['id']

        for _ in range(min(target,resources['task_workers'])):
            submit_next()
        publish(pending)
        while pending:
            finished,_=wait(pending,timeout=20,return_when=FIRST_COMPLETED)
            for future in finished:
                case_id=pending.pop(future)
                try:
                    results[case_id]=future.result()
                except BrokenProcessPool as error:
                    raise ProcessFailure(f'Test96 worker exited while evaluating {case_id}') from error
                submit_next()
            publish(pending)
    return [results[case['id']] for case,_ in requests]


def run_suite(work):
    from ffgd_v2_test96 import METHOD_IDENTITIES

    torch.set_num_threads(1)
    directory,_,freeze_file,freeze,plan,backend,policy=_study(work)
    manifest=directory/'frozen/manifest.json'
    cases=read_json(manifest)['problems']
    names=tuple(METHOD_IDENTITIES)
    requests=[]
    for index,case in enumerate(cases):
        shift=index%len(names)
        order=names[shift:]+names[:shift]
        methods={key:METHOD_IDENTITIES[key] for key in order}
        requests.append((case,methods))
    resources=read_json(directory/'frozen/protocol.json')['execution_resources']
    results=_parallel_suite(work,directory/'tasks',requests,plan,backend,freeze['head_sha256'],policy,resources)
    if sum(len(row['arms']) for row in results)!=576 or sum(len(group['records']) for row in results for group in row['arms'].values())!=1728:
        raise ValueError('Test96 requests are incomplete')
    comparison=directory/'comparison.json'
    _write_frozen(comparison,dict(cases=results,manifest_sha256=digest(manifest),freeze_sha256=digest(freeze_file),
                                  requested_candidates=1728,execution_resources=resources))
    return done([comparison], '1,728 条请求候选和 576 个任务方法组均保存真实终态',
                completed_candidates=1728,completed_method_tasks=576)


def _audit_process_failures(folder, group, runtime, command, problem_file=None, reference_sha256=None, reference_strategy=None):
    attempts = group['runtime_attempts']
    files = sorted(folder.glob('attempt_*.json'))
    if len(attempts) not in (1, 2) or files != [folder/f'attempt_{index}.json' for index in range(1, len(attempts)+1)]:
        raise ValueError(f'Process failure attempts are incomplete: {folder}')
    for index, (file, attempt) in enumerate(zip(files, attempts), start=1):
        terminal = read_json(runtime/f'attempt_{index}'/'terminal_failure.json')
        if (read_json(file) != attempt or terminal['outcome'] != attempt
                or terminal['command'][1:] != command or attempt['run'] is not None
                or not np.isfinite(attempt['elapsed_seconds']) or attempt['elapsed_seconds'] < 0):
            raise ValueError(f'Process failure differs from the original CLI receipt: {file}')
    codes = [attempt['exit_code'] & 0xffffffff for attempt in attempts]
    timeout = attempts[-1]['status'] == 'PROCESS_TIMEOUT' and codes[-1] == 124
    aborted = len(attempts) == 2 and all(code == 0xc0000005 for code in codes)
    if not (timeout or aborted) or any(code != 0xc0000005 for code in codes[:-1]):
        raise ValueError(f'Unregistered process failure or retry sequence: {folder}')
    process_seconds = sum(attempt['elapsed_seconds'] for attempt in attempts)
    plan_file = folder/'plan.json'
    settings = read_json(plan_file).get('public_hint_receipt') if plan_file.is_file() else None
    frontend = 0.
    if settings is not None:
        from .task_condition import cached_public_reference

        if problem_file is None or (reference_sha256 is not None and settings['sha256'] != reference_sha256):
            raise ValueError(f'Failed planning frontend differs from the frozen task reference: {folder}')
        reference = cached_public_reference(settings, problem_file)
        frontend = reference['equivalent_wall_seconds']
        if (not np.isfinite(frontend) or frontend < 0
                or (reference_strategy is not None and reference['strategy'] != reference_strategy)
                or group.get('process_attempt_seconds') != process_seconds
                or group.get('equivalent_frontend_seconds') != frontend
                or group.get('public_hint_receipt_sha256') != settings['sha256']):
            raise ValueError(f'Failed planning frontend or process timing differs from frozen inputs: {folder}')
    elif reference_sha256 is not None:
        raise ValueError(f'Failed planning request is missing its frozen public frontend: {folder}')
    if group['unit_wall_seconds'] != process_seconds+frontend:
        raise ValueError(f'Failed planning total time differs from process plus frontend time: {folder}')
    reason = 'PROCESS_TIMEOUT' if timeout else 'NATIVE_PROCESS_FAILED'
    if any(row['status'] != reason for row in group['records']):
        raise ValueError(f'Candidate failures disagree with the terminal process verdict: {folder}')


def _audit_planning_group(folder, group, method, problem, *, identity, profile, config):
    from ffgd_v2_guidance_ablation import NONLEARNED, POST
    from ffgd_verify_multimodal import metrics

    seeds = config['candidate_seeds']
    requests = list(enumerate(seeds))
    duration = problem['task']['duration']
    if (read_json(folder/'verified_stage.json') != group
            or [(row['candidate_index'], row['seed']) for row in group['records']] != requests):
        raise ValueError(f'Planning group differs from its registered request: {folder}')
    if group['run'] is None:
        if group['selection'] is not None or group.get('v1_selection') is not None or not group['runtime_attempts'] or any(
            row['status'] not in ('PROCESS_TIMEOUT', 'NATIVE_PROCESS_FAILED') or not row['accounting_incomplete']
            for row in group['records']
        ):
            raise ValueError(f'Unexplained missing CLI archive: {folder}')
        args = ['benchmark', '--config', str(folder/'benchmark.json')] if method in (*NONLEARNED, POST) else [
            'plan', '--config', str(folder/'plan.json'), '--task', str(identity['problem_file'])]
        strategy = 'H0' if method in NONLEARNED[:2] else 'PRIMARY'
        _audit_process_failures(folder, group, identity['runtime'], ['-m', 'ffgd.cli', *args],
                                identity['problem_file'], identity.get('reference'), strategy)
        for row in group['records']:
            expected = metrics(dict(seed=row['seed'],index=row['candidate_index'],status=row['status']),duration)
            expected.update(failures=[row['status']],accounting=dict.fromkeys(config['physical_budget'],0),
                            validation_elapsed_seconds=None)
            if (any(key not in row or row[key] != value for key,value in expected.items())
                    or any(row.get(key) is not None for key in ('motion_quality','motion_quality_score'))):
                raise ValueError(f'An unmeasured process failure carries candidate metrics: {folder}')
        return Counter(process_failed_requests=len(requests)), Counter(), Counter()

    run = Path(group['run'])
    unit = read_json(run/'manifest.json')
    manifest = read_json(run/'planning_manifest.json')
    result = read_json(run/'planning_result.json')
    sentinel = read_json(run/'architecture_sentinel.json')
    if sentinel['forbidden_calls'] or not sentinel['file_audit_enforced'] or sentinel['call_audit_backend'] != 'trace':
        raise ValueError(f'Original architecture audit rejected the planning run: {run}')
    expected_problem = dict(problem, initial=dict(snapshot_file='initial_state.npz'))
    if read_json(run/'problem.json') != expected_problem:
        raise ValueError(f'Archived execution problem differs from the public task: {run}')
    public_snapshot = identity['snapshot']
    with np.load(run/'initial_state.npz', allow_pickle=False) as saved_initial:
        np.testing.assert_array_equal(saved_initial['state'], public_snapshot.state)
        if int(saved_initial['mask']) != public_snapshot.mask or str(saved_initial['model_hash']) != public_snapshot.model_hash:
            raise ValueError(f'CLI initial state differs from the public snapshot: {run}')
    ledger = manifest['total_physical_budget']
    budget = manifest['budget']
    if (unit.get('end') is None or unit['source_hash'] != identity['code']
            or manifest['method'] != method or read_json(run/'submitted_problem.json') != problem
            or manifest['profile'] != profile or group['profile'] != profile
            or budget['seeds'] != seeds or budget['max_wall_seconds'] != max(config['wall_seconds'])
            or budget['sampling']['steps'] != 32
            or unit['resources']['reserved_cpus'] != identity['cpu_threads']
            or ledger['total'] != config['physical_budget'] or ledger['scope'] != 'BACKEND_ONLY'
            or group['initial_state_hash'] != identity['initial']
            or manifest['initial_state_hash'] != identity['initial']
            or manifest['robot_model_hash'] != public_snapshot.model_hash
            or manifest['scene_hash'] != identity['scene']
            or manifest['scene_hash'] != group['scene_hash']
            or manifest.get('public_reference_origin_sha256') != group['public_reference_origin_sha256']
            or manifest['public_prior']['reference_receipt_sha256'] != identity['reference']):
        raise ValueError(f'CLI archive differs from the frozen planning contract: {run}')
    if (result['requested_candidates'] != len(seeds)
            or [(row['index'], row['seed']) for row in result['records']] != requests
            or result['selected_index'] != group['selection']
            or result.get('v1_selected_index') != group['v1_selection']
            or result['wall_seconds'] != group['unit_wall_seconds']
            or unit['wall_seconds'] != group['setup_and_process_wall_seconds']):
        raise ValueError(f'Raw outcomes differ in registered seeds, selection or wall time: {run}')

    expected_network_calls = 0 if method in NONLEARNED else 32
    quality_ranking = result['quality_ranking']
    scores = {item['index']:item['score'] for item in quality_ranking}
    observed = Counter()
    physical = Counter()
    queries = Counter()
    for raw, row in zip(result['records'], group['records']):
        candidate_dir = run/f"candidate_{raw['index']:03d}"
        counts = raw.get('total_physical_counts')
        report = raw.get('validation', {})
        expected = dict(metrics(raw,duration),accounting=counts if counts is not None else ledger['frontend'],
                        energy_query_counters=raw.get('query_counters',{}),status_detail=raw.get('error'),
                        validation_elapsed_seconds=raw.get('validation_elapsed_seconds'),
                        terminal_errors=report.get('task_errors',[]),motion_quality=report.get('motion_quality'),
                        motion_quality_score=scores.get(raw['index']),selected=raw['index']==result['selected_index'])
        if (read_json(candidate_dir/'candidate.json') != raw
                or any(key not in row or row[key] != value for key,value in expected.items())):
            raise ValueError(f'Candidate summary differs from the source record: {candidate_dir}')
        query_counts = raw.get('query_counters', {})
        if counts is not None:
            if any(not 0 <= counts[name] <= cap for name, cap in config['physical_budget'].items()):
                raise ValueError(f'Physical budget exceeded: {candidate_dir}')
            attempted_energy = query_counts.get('attempted_energy_evaluations', raw.get('physical_energy_evaluations'))
            measured = dict(energy_evaluations=attempted_energy, gradient_evaluations=query_counts['full_energy_gradients'],
                            local_metric_refreshes=query_counts['local_metric_refreshes'])
            if counts != measured:
                raise ValueError(f'Charged physics calls differ from the backend counters: {candidate_dir}')
            physical.update(counts)
            observed['physical_counter_records'] += 1
        calls = raw.get('observed_network_calls')
        if calls is not None:
            if not 0 <= calls <= expected_network_calls:
                raise ValueError(f'Network budget exceeded: {candidate_dir}')
            observed['network_counter_records'] += 1
            observed['network_calls'] += calls
        queries.update(query_counts)
        if raw['sampled']:
            with np.load(candidate_dir/'candidate.npz', allow_pickle=False) as arrays:
                saved = Candidate(arrays['control'], float(arrays['duration']), int(arrays['seed']))
            if saved.identity != raw['identity'] or saved.seed != row['seed'] or saved.duration != problem['task']['duration']:
                raise ValueError(f'Saved trajectory identity changed: {candidate_dir}')
            observed['sampled_trajectories'] += 1
        if raw['validated']:
            report = read_json(candidate_dir/'validation.json')
            if not raw['sampled']:
                raise ValueError(f'Validated candidate has no recorded trajectory: {candidate_dir}')
            if (report != raw['validation'] or not report['input_unchanged']
                    or report['input_hash'] != input_identity(saved, public_snapshot, identity['task'])
                    or report.get('output_candidate_hash', raw['identity']) != raw['identity']
                    or calls != expected_network_calls):
                raise ValueError(f'Read-only verdict or validated network count changed: {candidate_dir}')
            observed['native_validation_records'] += 1
        if row['status'] in ('PLAN_VALID', 'REJECTED'):
            if not raw['validated'] or raw['validation']['status'] != row['status']:
                raise ValueError(f'Strict verdict has no matching independent validation archive: {candidate_dir}')
            observed['native_strict_verdict_records'] += 1
        if row['status'] == 'PLAN_VALID':
            report = raw['validation']
            if (not raw['validated'] or report['status'] != 'PLAN_VALID' or not report['gates']
                    or report['output_candidate_hash'] != raw['identity']
                    or not all(report['gates'].values()) or row['validation_elapsed_seconds'] > budget['max_wall_seconds']
                    or not isinstance(report.get('motion_quality'),dict) or not report['motion_quality']):
                raise ValueError(f'Trajectory was accepted without passing the original hard gates: {candidate_dir}')
    valid = [row['candidate_index'] for row in group['records'] if row['status'] == 'PLAN_VALID']
    selected, v1_selected = group['selection'], group['v1_selection']
    if (len(valid) != result['valid'] or len(quality_ranking) != len(valid) or set(scores) != set(valid)
            or any(not np.isfinite(value) for value in scores.values())
            or any((index is None) != (not valid) or (index is not None and index not in valid)
                   for index in (selected,v1_selected))):
        raise ValueError(f'Final selection violates the hard feasibility gate: {run}')
    return observed, physical, queries


def _audit_initial_pairs(case):
    left, right = (case['arms'][key]['run'] for key in ('B3', 'B4'))
    paired = 0
    unavailable = []
    for index, (bare_request, post_request) in enumerate(zip(case['arms']['B3']['records'], case['arms']['B4']['records'])):
        raw_bare = None if left is None else read_json(Path(left)/f'candidate_{index:03d}/candidate.json')
        raw_post = None if right is None else read_json(Path(right)/f'candidate_{index:03d}/candidate.json')
        sampled = raw_bare is not None and raw_bare['sampled']
        initialized = raw_post is not None and 'initial_hash' in raw_post
        free = None
        initial = None
        if sampled:
            with np.load(Path(left)/f'candidate_{index:03d}/candidate.npz', allow_pickle=False) as arrays:
                free = arrays['free']
        if initialized:
            initial = np.load(Path(right)/f'candidate_{index:03d}/initial_free.npy', allow_pickle=False)
            if sha256(initial.tobytes()).hexdigest() != raw_post['initial_hash']:
                raise ValueError(f'Post-optimization initializer identity changed: {case["id"]}/{index}')
        if sampled and initialized:
            np.testing.assert_array_equal(free, initial)
            paired += 1
        else:
            unavailable.append(dict(task=case['id'], candidate=index, seed=bare_request['seed'],
                                    bare_status=bare_request['status'], post_status=post_request['status'],
                                    bare_sampled=sampled, post_initialized=initialized))
    return paired, unavailable


def _audit_sampling_pairs(case, seeds, nodes, checkpoint_sha256):
    methods = ('B3', 'B4', 'B5')
    raw_by_method = {}
    for method in methods:
        stage = case['arms'][method]
        if [(row['candidate_index'], row['seed']) for row in stage['records']] != list(enumerate(seeds)):
            raise ValueError(f'Learned candidate requests differ from the registered seeds: {case["id"]}/{method}')
        if stage['run'] is None:
            continue
        run = Path(stage['run'])
        manifest = read_json(run/'planning_manifest.json')
        if manifest['checkpoint']['sha256'] != checkpoint_sha256:
            raise ValueError(f'Learned arm did not use the frozen checkpoint: {run}')
        raw_by_method[method] = [read_json(run/f'candidate_{index:03d}'/'candidate.json') for index in range(len(seeds))]
    compared = dict.fromkeys(('initial_noise_hash', 'ddim_noise_levels'), 0)
    unavailable = []
    for index, seed in enumerate(seeds):
        observed = {field:{} for field in compared}
        status = {}
        for method in methods:
            summary = case['arms'][method]['records'][index]
            status[method] = dict(status=summary['status'], network_calls=summary['network_calls'])
            if method not in raw_by_method:
                continue
            raw = raw_by_method[method][index]
            if (raw['index'] != index or raw['seed'] != seed or raw['status'] != summary['status']
                    or raw.get('observed_network_calls') != summary['network_calls']
                    or raw.get('initial_noise_hash') != summary['initial_noise_hash']
                    or raw.get('ddim_noise_levels') != summary['noise_levels']):
                raise ValueError(f'Paired learned summary differs from the original candidate: {case["id"]}/{method}/{seed}')
            for field, values in observed.items():
                if raw.get(field) is not None:
                    values[method] = raw[field]
            if raw.get('ddim_noise_levels') is not None and raw['ddim_noise_levels'] != nodes:
                raise ValueError(f'Observed DDIM nodes differ from the registered schedule: {case["id"]}/{method}/{seed}')
        missing = {}
        for field, observed_methods in observed.items():
            values = list(observed_methods.values())
            if values and any(value != values[0] for value in values[1:]):
                raise ValueError(f'Paired learned candidates disagree on {field}: {case["id"]}/{seed}')
            if len(values) == len(methods):
                compared[field] += 1
            else:
                missing[field] = [method for method in methods if method not in observed_methods]
        if missing:
            unavailable.append(dict(task=case['id'], candidate=index, seed=seed, missing=missing, methods=status))
    return compared, unavailable


def _planning_outcome_class(row):
    status = row['status']
    if status in ('PLAN_VALID','REJECTED'):
        return status
    if status in ('PROCESS_TIMEOUT','NATIVE_PROCESS_FAILED'):
        return 'PROCESS_FAILURE'
    if (row.get('status_detail') or '').startswith(('RESOURCE_WALL_BUDGET_EXHAUSTED','RESOURCE_MEMORY_BUDGET_EXHAUSTED')):
        return 'RUNTIME_RESOURCE_LIMIT'
    if status == 'NOT_RUN_BUDGET_EXHAUSTED':
        return 'REGISTERED_BUDGET_NOT_STARTED'
    if status == 'INCOMPLETE_BUDGET':
        return 'REGISTERED_BUDGET_INCOMPLETE'
    if status == 'INCOMPLETE_VALIDATION':
        return 'INCOMPLETE_HARD_VALIDATION'
    if status == 'FAILED_NUMERICAL':
        return 'NUMERICAL_FAILURE'
    return 'OTHER_TERMINAL_OUTCOME'


def _planning_observation_coverage(cases):
    from ffgd_v2_test96 import CONTRASTS, METHOD_IDENTITIES

    hard = {'PLAN_VALID','REJECTED'}
    infrastructure = {'PROCESS_FAILURE','RUNTIME_RESOURCE_LIMIT'}
    methods = {}
    by_task = [{name:{row['seed']:_planning_outcome_class(row) for row in case['arms'][name]['records']}
                for name in METHOD_IDENTITIES} for case in cases]
    for name in METHOD_IDENTITIES:
        tasks = [case[name] for case in by_task]
        classes = Counter(kind for seeds in tasks for kind in seeds.values())
        statuses = Counter(row['status'] for case in cases for row in case['arms'][name]['records'])
        methods[name] = dict(candidate_requests=sum(classes.values()), task_requests=len(tasks),
                             candidate_terminal_statuses=dict(statuses), candidate_outcome_classes=dict(classes),
                             strict_verdict_candidates=sum(classes[key] for key in hard),
                             strict_verdict_tasks=sum(bool(hard.intersection(seeds.values())) for seeds in tasks),
                             infrastructure_candidates=sum(classes[key] for key in infrastructure),
                             registered_budget_limited_candidates=classes['REGISTERED_BUDGET_NOT_STARTED']+classes['REGISTERED_BUDGET_INCOMPLETE'])
    effects = {}
    for left,right in CONTRASTS:
        paired = [sum(kind in hard and case[right].get(seed) in hard for seed,kind in case[left].items()) for case in by_task]
        full = sum(0 < count == len(case[left]) == len(case[right]) for count,case in zip(paired,by_task))
        limited = sum(bool(infrastructure.intersection((*case[left].values(), *case[right].values()))) for case in by_task)
        total = sum(paired)
        if not total:
            scope = 'NO_PAIRED_HARD_VERDICTS'
        elif limited:
            scope = 'INFRASTRUCTURE_LIMITED'
        elif full != len(cases):
            scope = 'PARTIAL_PAIRED_HARD_VERDICTS'
        else:
            scope = 'FULL_PAIRED_HARD_VERDICTS'
        effects[f'{left}_minus_{right}'] = dict(task_pairs_requested=len(cases), full_physical_pair_tasks=full,
                                                tasks_with_paired_hard_verdict=sum(count>0 for count in paired),
                                                paired_hard_verdict_candidates=total,
                                                tasks_with_infrastructure_failure=limited, evidence_scope=scope)
    supplemental = effects.pop('B5_minus_B2')
    return dict(methods=methods,primary_contrasts=effects,supplemental_contrasts={'B5_minus_B2':supplemental})


def audit_suite(work):
    from ffgd_v2_test96 import METHOD_IDENTITIES

    directory, config, freeze_file, freeze, plan, _, _ = _study(work)
    comparison = directory/'comparison.json'
    suite = read_json(comparison)
    manifest = directory/'frozen/manifest.json'
    check_digest(manifest, suite['manifest_sha256'])
    check_digest(freeze_file, suite['freeze_sha256'])
    frozen = read_json(manifest)
    frozen_cases = frozen['problems']
    witnesses = frozen['witness_index']
    cases = suite['cases']
    if ([case['id'] for case in cases] != [case['id'] for case in frozen_cases]
            or [row['task'] for row in witnesses] != [case['id'] for case in frozen_cases]
            or len(cases) != 96 or frozen['full_witness_validation_count'] != len(witnesses)):
        raise ValueError('Formal task identities or task order differ from the frozen manifest')
    protocol = read_json(directory/'frozen/protocol.json')
    check_digest(plan['profile'], protocol['inputs']['numerical_profile_sha256'])
    profile = read_json(plan['profile'])
    if profile != protocol['hard_tolerances']:
        raise ValueError('Formal hard tolerances differ from the frozen task protocol')
    resources = protocol['execution_resources']
    if resources != suite['execution_resources']:
        raise ValueError('The Test96 worker allocation differs from the frozen resource policy')
    methods = tuple(METHOD_IDENTITIES)
    counts = Counter()
    by_method = {method: dict(observed=Counter(), physical=Counter(), queries=Counter()) for method in methods}
    requested = optimized = paired = 0
    unavailable_pairs = []
    sampling_matches = Counter()
    unavailable_sampling_pairs = []
    nodes = sampling_schedule(SamplingBudget(**plan['budget']['sampling']))[1].tolist()
    for index, (case, frozen_case) in enumerate(zip(cases, frozen_cases)):
        offset = index % len(methods)
        order = methods[offset:] + methods[:offset]
        if (tuple(case['order']) != order or set(case['arms']) != set(methods)
                or any(case.get(key) != value for key, value in frozen_case.items())):
            raise ValueError(f'Formal task metadata or method order changed: {case["id"]}')
        problem_file = directory/'frozen'/frozen_case['path']
        check_digest(problem_file, frozen_case['sha256'])
        problem = read_json(problem_file)
        initial_file = problem_file.parent/problem['initial']['snapshot_file']
        check_digest(initial_file, frozen_case['initial_state_sha256'])
        with np.load(initial_file, allow_pickle=False) as snapshot:
            initial_hash = sha256(snapshot['state'].tobytes()).hexdigest()
        robot, snapshot, task, _ = load_problem(problem_file)
        _test96_witness_identity(problem_file,frozen_case,snapshot,task,expected=witnesses[index])
        reference_hash = check_digest(directory/'references'/f"{case['id']}.json", case['reference_sha256'])
        identity = dict(code=freeze['head_sha256'], cpu_threads=resources['cpu_threads_per_method'],
                        initial=initial_hash, reference=reference_hash, problem_file=problem_file,
                        snapshot=snapshot, task=task, scene=robot.scene.identity)
        for method in order:
            group = case['arms'][method]
            records = group['records']
            folder = directory/'tasks'/case['id']/method
            runtime_id = sha256(folder.relative_to(work.output).as_posix().encode('utf-8')).hexdigest()[:20]
            identity['runtime'] = work.output/'cli_runtime'/runtime_id
            observed, physical, queries = _audit_planning_group(folder, group, METHOD_IDENTITIES[method], problem,
                                                                identity=identity, profile=profile, config=config)
            by_method[method]['observed'].update(observed)
            by_method[method]['physical'].update(physical)
            by_method[method]['queries'].update(queries)
            counts.update(row['status'] for row in records)
            requested += len(records)
            optimized += len(records) if method != 'B3' else 0
        matches, unavailable = _audit_initial_pairs(case)
        paired += matches
        unavailable_pairs.extend(unavailable)
        compared, unavailable = _audit_sampling_pairs(case, config['candidate_seeds'], nodes, freeze['weights_sha256'])
        sampling_matches.update(compared)
        unavailable_sampling_pairs.extend(unavailable)
        work.progress(dict(operation='AUDIT_TEST96_CLI_ARCHIVES', completed_tasks=index+1,
                           requested_tasks=len(cases), audited_candidate_requests=requested))
    if (requested, optimized) != (1728, 1440):
        raise ValueError('Formal candidate and optimized denominators differ from the protocol')
    coverage = _planning_observation_coverage(cases)
    for name, evidence in coverage['methods'].items():
        if evidence['strict_verdict_candidates'] != by_method[name]['observed']['native_strict_verdict_records']:
            raise ValueError(f'Formal strict verdict coverage differs from the independent validation archives: {name}')
    audit=directory/'audit.json'
    _write_frozen(audit,dict(comparison_sha256=digest(comparison),planning_source_sha256=freeze['head_sha256'],
                            requests=requested,optimized_requests=optimized,statuses=dict(counts),
                            bitwise_B3_B4_initial_matches=paired,max_available_B3_B4_initial_pairs=288,
                            unavailable_B3_B4_initial_pairs=unavailable_pairs,
                            B3_B4_B5_sampling_matches=sampling_matches, unavailable_B3_B4_B5_sampling_pairs=unavailable_sampling_pairs,
                            budget=config['physical_budget'],ddim_calls=32,observations_by_method=by_method,
                            observation_coverage=coverage))
    return done([audit], '正式预算、候选身份、只读验收及可比较的裸采样初值已核验')


def analyze_suite(work):
    from ffgd_v2_test96 import analyze

    directory,config,_,_,_,_,_=_study(work)
    comparison=directory/'comparison.json'
    audit=directory/'audit.json'
    checks=read_json(audit)
    check_digest(comparison, checks['comparison_sha256'])
    cases=read_json(comparison)['cases']
    coverage=_planning_observation_coverage(cases)
    if coverage != checks['observation_coverage']:
        raise ValueError('Analysis observation coverage differs from the committed Test96 audit')
    result=analyze(cases,config,registered_protocol=True)
    limit=max(config['wall_seconds'])
    for method,stats in result['methods'].items():
        first=[min((row['validation_elapsed_seconds'] for row in case['arms'][method]['records']
                    if row['status']=='PLAN_VALID'),default=limit) for case in cases]
        stats['limited_mean_first_valid_seconds']=mean(first)
    analysis=directory/'analysis.json'
    _write_frozen(analysis,dict(result,comparison_sha256=digest(comparison),audit_sha256=digest(audit),
                                observation_coverage=coverage,resampling_unit='independent task within stratum',
                                quality_resampling_scope='pooled paired B5/B2 tasks with both selected plans'))
    return done([analysis], '独立任务分层配对区间、两项 Holm 校正及共同成功质量已复算')


def compare_budgets(work):
    from ffgd_analyze_joint_pair_test import method_stats
    from ffgd_v2_test96 import METHOD_IDENTITIES

    torch.set_num_threads(1)
    directory,config,_,freeze,plan,backend,policy=_study(work)
    output=work.output/'benchmarks/budget'
    registered=read_json(output/'manifest.json')
    check_digest(directory/'frozen/manifest.json',registered['source_sha256'])
    selected=set(registered['tasks'])
    original=[case for case in read_json(directory/'comparison.json')['cases'] if case['id'] in selected]
    if len(original)!=16:
        raise ValueError('The preregistered budget subset requires exactly sixteen real tasks')
    results={'12':original}
    resources=read_json(directory/'frozen/protocol.json')['execution_resources']
    for updates in (6,24):
        requests=[(case,{key:METHOD_IDENTITIES[key] for key in case['order'] if key!='B3'}) for case in original]
        attempts=_parallel_suite(work,output/f'updates_{updates}',requests,plan,backend,freeze['head_sha256'],policy,resources,
                                 updates=updates)
        for case,measured in zip(original,attempts):
            if case['id'] != measured['id']:
                raise ValueError('Budget comparison would reuse the bare trajectory of another task')
            measured['arms']['B3']=case['arms']['B3']
            measured['bare_reused_from_main']=True
        results[str(updates)]=attempts
    summaries={}
    pairing_by_budget = {}
    nodes = sampling_schedule(SamplingBudget(**plan['budget']['sampling']))[1].tolist()
    limit=max(config['wall_seconds'])
    for updates,cases in results.items():
        that_budget = dict(bitwise_B3_B4_initial_matches=0, unavailable_B3_B4_initial_pairs=[],
                           B3_B4_B5_sampling_matches=Counter(), unavailable_B3_B4_B5_sampling_pairs=[])
        for case in cases:
            matches, unavailable = _audit_initial_pairs(case)
            that_budget['bitwise_B3_B4_initial_matches'] += matches
            that_budget['unavailable_B3_B4_initial_pairs'].extend(unavailable)
            compared, unavailable = _audit_sampling_pairs(case, registered['candidate_seeds'], nodes, freeze['weights_sha256'])
            that_budget['B3_B4_B5_sampling_matches'].update(compared)
            that_budget['unavailable_B3_B4_B5_sampling_pairs'].extend(unavailable)
        pairing_by_budget[updates] = that_budget
        stats={name:method_stats([dict(stages=case['arms']) for case in cases],name,config['wall_seconds'])
               for name in METHOD_IDENTITIES}
        for name,metric in stats.items():
            first=[min((row['validation_elapsed_seconds'] for row in case['arms'][name]['records']
                        if row['status']=='PLAN_VALID'),default=limit) for case in cases]
            metric['limited_mean_first_valid_seconds']=mean(first)
            measured=[row for case in cases for row in case['arms'][name]['records'] if not row.get('accounting_incomplete')]
            metric['mean_actual_backend_counts']={key:mean(row['accounting'][key] for row in measured) if measured else None
                                                  for key in config['physical_budget']}
            metric['measured_backend_count_rows']=len(measured)
        summaries[updates]=stats
    comparison,analysis=output/'comparison.json',output/'analysis.json'
    _write_frozen(comparison,dict(manifest_sha256=digest(output/'manifest.json'),cases_by_update_cap=results,
                                  source_primary_comparison_sha256=digest(directory/'comparison.json')))
    _write_frozen(analysis,dict(comparison_sha256=digest(comparison),by_update_cap=summaries,
                                failed_requests_time_limit_seconds=limit,includes_equivalent_frontend_wall=True,
                                pairing_by_update_cap=pairing_by_budget))
    return done([comparison,analysis], '16 个预登记任务的 6/12/24 次更新质量、预算和墙钟曲线齐全')


def report_suite(work):
    directory, config, freeze_file,_,_,_,_=_study(work)
    comparison, analysis, audit=(directory/name for name in ('comparison.json','analysis.json','audit.json'))
    results=read_json(analysis)
    checks=read_json(audit)
    check_digest(comparison,results['comparison_sha256'])
    check_digest(comparison,checks['comparison_sha256'])
    check_digest(audit,results['audit_sha256'])
    check_digest(freeze_file,read_json(comparison)['freeze_sha256'])
    coverage=results['observation_coverage']
    if coverage != checks['observation_coverage']:
        raise ValueError('Report observation coverage differs from the committed Test96 audit')
    output=work.output/'reports'
    output.mkdir(parents=True,exist_ok=True)
    verdicts={name:effect.get('meets_joint_advantage_criterion') for name,effect in results['primary_paired_contrasts'].items()
              if name in ('B4_minus_B2','B5_minus_B4')}
    lines=['# Test96 正式规划实验','',
           '96 个冻结任务覆盖四个时长与净空分层。六组各使用三枚配对种子，共 1,728 条请求。','',
           '| 方法 | 候选严格通过 | 至少一条通过的任务 | 限制平均首解时间（秒） |',
           '|---|---:|---:|---:|']
    for name,metric in results['methods'].items():
        lines.append(f"| {name} | {metric['candidate_passes']}/{metric['candidates']} | {metric['tasks_passed']}/{metric['tasks']} | "
                     f"{metric['limited_mean_first_valid_seconds']:.2f} |")
    lines+=['','| 方法 | 独立裁决候选 | 至少一项独立裁决的任务 | 未启动或中止于登记预算 | 进程或运行环境失败 | 未完成硬验收 | 数值异常 | 其他终态 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,row in coverage['methods'].items():
        classes=row['candidate_outcome_classes']
        lines.append(f"| {name} | {row['strict_verdict_candidates']}/{row['candidate_requests']} | "
                     f"{row['strict_verdict_tasks']}/{row['task_requests']} | {row['registered_budget_limited_candidates']} | "
                     f"{row['infrastructure_candidates']} | {classes.get('INCOMPLETE_HARD_VALIDATION',0)} | "
                     f"{classes.get('NUMERICAL_FAILURE',0)} | {classes.get('OTHER_TERMINAL_OUTCOME',0)} |")
    lines+=['','操作性成功率包含全部请求。未取得独立裁决的请求仍计入分母，物理测量覆盖另列。','',
            f"两项主比较采用至少 +{config['practical_candidate_difference']*100:.0f} 个百分点、95% 区间下界大于零和 Holm 校正 p 小于 0.05 的联合判据。",'']
    for name, met in verdicts.items():
        effect=results['primary_paired_contrasts'][name]
        paired=coverage['primary_contrasts'][name]
        low,high=effect['ci95']
        lines.append(f"- {name.replace('_minus_','−')} 为 {100*effect['difference']:+.2f} 个百分点，95% 区间 "
                     f"[{100*low:+.2f}, {100*high:+.2f}]，校正 p 为 {effect['holm_p_value']:.4f}。"
                     f"{'满足' if met else '未满足'}操作性联合判据。"
                     f"{paired['full_physical_pair_tasks']}/{paired['task_pairs_requested']} 个任务获得全部配对独立裁决，"
                     f"{paired['tasks_with_infrastructure_failure']} 个任务存在进程或运行环境失败。")
        if paired['evidence_scope'] != 'FULL_PAIRED_HARD_VERDICTS':
            lines.append('  物理配对证据有缺失，该估计只能报告固定预算下的请求级表现，机制归因仍有限。')
    extra=results['primary_paired_contrasts']['B5_minus_B2']
    low,high=extra['ci95']
    quality=results['quality']['B5_minus_B2_paired_selected']
    lines+=['',f"补充比较 B5−B2 为 {100*extra['difference']:+.2f} 个百分点，95% 区间 [{100*low:+.2f}, {100*high:+.2f}]。",
            f"B5 与 B2 在 {quality['tasks']} 个共同成功任务上有双侧入选轨迹。运动质量以共同成功子集为分母。",
            '分层结果和共同成功质量见 [Test96 分析](../benchmarks/test96/analysis.json)。',
            '全部请求终态、网络调用、物理计数和预算见 [Test96 审计](../benchmarks/test96/audit.json)。',
            '数值可行性由原生加密网格验收给出。原生执行和独立重放在 S6 核验。','']
    report=output/'test96.md'
    report.write_text('\n'.join(lines),encoding='utf-8')
    claims=output/'claim_matrix.json'
    _write_frozen(claims,dict(test96_analysis_sha256=digest(analysis),audit_sha256=digest(audit),
                              advantages=verdicts,strict_pass_counts={name:row['candidate_passes'] for name,row in results['methods'].items()},
                              advantage_scope='OPERATIONAL_FULL_REQUEST_DENOMINATOR', observation_coverage=coverage,
                              common_success_quality_tasks=quality['tasks'],
                              requested_candidates=checks['requests'],selection_is_read_only=True,
                              ode_validation_scope='NUMERICAL_NATIVE_REFINEMENT',execution_status='PENDING_S6'))
    return done([report,claims], 'Test96 正式结果、完整分母和两项主比较的结论边界已写入证据')
