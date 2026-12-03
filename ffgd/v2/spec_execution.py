"""Run the selected plans through the existing native execution and replay path."""
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from hashlib import sha256
import multiprocessing as mp
import os
from pathlib import Path
from zipfile import BadZipFile

from filelock import FileLock
import numpy as np
import psutil
import torch

from ..orchestration import atomic_json
from ..contracts import Candidate
from ..trajectory import basis
from .campaign import BlockedWork, ProcessFailure, done
from .dataset import _exclude_holdout
from .history import check_digest, digest, read_json
from .spec_dataset import _dataset_files, _write_frozen
from .spec_guidance import reference_receipt
from .spec_test96 import _study


NATIVE_TASK_WORKER_LIMIT = 3


def _runtime_path(folder, campaign_output):
    identity = sha256(folder.relative_to(campaign_output).as_posix().encode('utf-8')).hexdigest()[:20]
    return campaign_output/'cli_runtime'/identity


def _execution_result(folder, stage, config, backend, *, campaign_output):
    from ffgd_v2_test96 import _execute_and_replay

    return _execute_and_replay(folder, stage, config, backend, runtime_root=_runtime_path(folder, campaign_output))


def _native_worker_count():
    physical_cpus = psutil.cpu_count(logical=False) or psutil.cpu_count() or 1
    available_gib = psutil.virtual_memory().available // 1024**3
    return min(NATIVE_TASK_WORKER_LIMIT, max(1, physical_cpus-2), max(1, (available_gib-4)//3))


def _initialize_native_worker():
    # The execute/replay CLI inherits these limits when it starts a fresh process.
    for variable in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[variable] = '1'
    torch.set_num_threads(1)


def _execute_native_task(campaign_output, output, case, options, backend):
    task_directory = output/case['id']
    task_directory.mkdir(parents=True, exist_ok=True)
    attempts = []
    with FileLock(str(task_directory/'task.lock')):
        for method in case['order']:
            stage = case['arms'][method]
            folder = task_directory/method
            result = _execution_result(folder, stage, options, backend, campaign_output=campaign_output)
            if stage['selection'] is not None and result['selection'] != stage['selection']:
                raise ValueError(f'Execution changed the selected candidate: {folder}')
            summary = dict(id=case['id'], method=method, planning_run=stage['run'], selected=stage['selection'], result=result)
            _write_frozen(folder/'execution_attempt.json', summary)
            attempts.append(summary)
    return attempts


def _parallel_native_execution(campaign_output, output, cases, options, backend, progress, *, workers):
    result_order = [case['id'] for case in cases]
    requests = {(case['id'], method) for case in cases for method in case['order']}
    completed, results = set(), {}
    remaining = iter(cases)
    last_progress = None

    def publish(active):
        nonlocal last_progress
        for case_id, method in requests-completed:
            if (output/case_id/method/'execution_attempt.json').is_file():
                completed.add((case_id, method))
        current = dict(operation='NATIVE_TEST96_EXECUTION', completed_method_tasks=len(completed),
                       requested_method_tasks=len(requests), completed_tasks=len(results),
                       requested_tasks=len(cases), active_tasks=sorted(active.values()), task_workers=workers)
        if current != last_progress:
            progress(current)
            last_progress = current

    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'),
                             initializer=_initialize_native_worker) as pool:
        active = {}

        def submit_next():
            case = next(remaining, None)
            if case is not None:
                future = pool.submit(_execute_native_task, campaign_output, output, case, options, backend)
                active[future] = case['id']

        for _ in range(min(len(cases), workers)):
            submit_next()
        publish(active)
        while active:
            finished, _ = wait(active, timeout=20, return_when=FIRST_COMPLETED)
            for future in finished:
                case_id = active.pop(future)
                try:
                    results[case_id] = future.result()
                except BrokenProcessPool as error:
                    raise ProcessFailure(f'Native execution worker exited while evaluating {case_id}') from error
                submit_next()
            publish(active)
    return [row for case_id in result_order for row in results[case_id]]


def execute_suite(work):
    directory,config,_,_,_,backend,_=_study(work)
    comparison=directory/'comparison.json'
    cases=read_json(comparison)['cases']
    if (len(cases) != 96 or len({case['id'] for case in cases}) != 96
            or any(len(case['order']) != 6 or len(set(case['order'])) != 6
                   or set(case['order']) != set(case['arms']) for case in cases)):
        raise ValueError('Execution requires all 96 Test96 tasks and six ordered methods per task')
    output=work.output/'executions/test96'
    options=output/'execution_config.json'
    _write_frozen(options,dict(physics_substeps=config['execution_physics_substeps']))
    attempts = _parallel_native_execution(work.output, output, cases, options, backend, work.progress,
                                          workers=_native_worker_count())
    if len(attempts)!=576:
        raise ValueError('Execution manifest must account for every Test96 method and task')
    report=output/'manifest.json'
    requested=sum(row['selected'] is not None for row in attempts)
    _write_frozen(report,dict(comparison_sha256=digest(comparison),method_task_groups=len(attempts),native_requests=requested,
                             attempts=attempts,execution_config_sha256=digest(options),
                             worker_policy=dict(max_concurrent_tasks=NATIVE_TASK_WORKER_LIMIT, cpu_threads_per_process=1,
                                                methods_serial_per_task=True)))
    return done([report,options],f'全部 {requested} 条入选候选已尝试原生执行，规划失败保留分母')


def _audit_process_exit(folder, runtime, phase, failure, command):
    terminal = read_json(runtime/phase/'terminal_failure.json')
    if (read_json(folder/f'{phase}_receipt.json') != failure or terminal['outcome'] != failure
            or terminal['command'][1:] != command or failure['run'] is not None
            or failure['exit_code'] & 0xFFFFFFFF not in (0xC0000005, 124)):
        raise ValueError(f'Native process failure is not bound to its original command: {folder}')


def _audit_native_attempt(folder, runtime, row, options, *, allow_legacy_replay_without_digest=False):
    from ffgd_v2_test96 import _check_replay_source_digest, _committed_resource_error, _trace_binding, _trace_path

    context = row['result']
    selected = row['selected']
    plan_status = 'PLAN_VALID' if selected is not None else 'NO_VALID_CANDIDATE'
    if context['plan_status'] != plan_status:
        raise ValueError(f'Execution plan verdict differs from the original selection: {folder}')
    if selected is None:
        if (context['execution_status'] != 'NOT_RUN_NO_PLAN' or context['replay_status'] != 'NOT_RUN_NO_PLAN'
                or context.get('execution_run') or context.get('replay_run')):
            raise ValueError(f'Invalid plan has native evidence or a native verdict: {folder}')
        return
    if context['selection'] != selected:
        raise ValueError(f'Execution selection changed: {folder}')
    plan = Path(row['planning_run'])
    execute_command = ['-m', 'ffgd.cli', 'execute', '--run', str(plan), '--config', str(options)]
    execution = Path(context['execution_run']) if context.get('execution_run') else None
    execution_failure = context.get('execution_process_failure')
    legacy_failure = context.get('process_failure')
    if execution_failure is None and not execution:
        execution_failure = legacy_failure
    if execution_failure:
        _audit_process_exit(folder, runtime, 'execution', execution_failure, execute_command)
        if context['execution_status'] != 'NATIVE_PROCESS_FAILED':
            raise ValueError(f'A terminated execution has an ordinary acceptance verdict: {folder}')
    if execution is None:
        if not execution_failure or context['replay_status'] != 'NOT_RUN_NO_EXECUTION_TRACE' or context.get('replay_run'):
            raise ValueError(f'Selected plan is missing its real execution outcome: {folder}')
        return
    unit = read_json(execution/'manifest.json')
    if unit['command'][1:] != execute_command or (not execution_failure and unit.get('end') is None):
        raise ValueError(f'Execution unit did not run the registered plan: {execution}')
    result_file = execution/'result.json'
    if not execution_failure:
        if result_file.is_file():
            acceptance_file = execution/'acceptance.json'
            result = read_json(result_file)
            report = read_json(acceptance_file) if acceptance_file.is_file() else result
            if (report['status'] != context['execution_status'] or report.get('gates') != context['execution_gates']
                    or report.get('task_errors') != context['execution_task_errors']
                    or (acceptance_file.is_file() and report != result['acceptance'])
                    or result['passed'] != (report['status'] == 'EXECUTION_VALID')
                    or result['passed'] != (unit['status'] == 'PASSED')):
                raise ValueError(f'Execution summary differs from its original verdict: {execution}')
        else:
            resource_error = _committed_resource_error(execution)
            if not resource_error or resource_error != context.get('execution_resource_error') or context['execution_status'] != 'INCOMPLETE_BUDGET':
                raise ValueError(f'Execution budget verdict lacks an underlying exception record: {execution}')
    trace = _trace_path(execution)
    replay_status = context['replay_status']
    replay_run = Path(context['replay_run']) if context.get('replay_run') else None
    if trace is None:
        if (context.get('recorded_trace') or replay_run or replay_status != 'NOT_RUN_NO_EXECUTION_TRACE'
                or context['execution_status'] == 'EXECUTION_VALID'):
            raise ValueError(f'Native verdict has no recorded input trace: {execution}')
        return
    if trace.name != context.get('recorded_trace'):
        raise ValueError(f'Native summary did not retain the original trace: {execution}')
    check_digest(trace, context['execution_sha256'])
    binding = _trace_binding(plan, selected, trace)
    steps, planned = binding['steps'], binding['planned_steps']
    full_trace = trace.name == 'execution.npz' and steps == planned and planned > 0
    if (context.get('selected_candidate_hash', binding['selected_candidate_hash']) != binding['selected_candidate_hash']
            or (context['execution_steps'], context['planned_steps']) != (steps, planned)
            or (context['execution_status'] == 'EXECUTION_VALID' and (not full_trace or not all(context['execution_gates'].values())))):
        raise ValueError(f'Execution verdict does not match the selected complete ledger: {trace}')
    replay_command = ['-m', 'ffgd.cli', 'replay', '--run', str(execution)]
    replay_failure = context.get('replay_process_failure', legacy_failure)
    if replay_status == 'REPLAY_PROCESS_FAILED':
        if replay_run or not replay_failure:
            raise ValueError(f'Replay process failure is missing its original outcome: {folder}')
        _audit_process_exit(folder, runtime, 'replay', replay_failure, replay_command)
        return
    if steps == 0 and replay_status == 'NOT_RUN_NO_RECORDED_INPUT' and replay_run is None:
        return
    if replay_run is None:
        raise ValueError(f'Independent replay was not recorded for available applied inputs: {trace}')
    unit = read_json(replay_run/'manifest.json')
    if unit['command'][1:] != replay_command or unit.get('end') is None:
        raise ValueError(f'Independent replay did not run its recorded source: {replay_run}')
    if replay_status == 'REPLAY_INCOMPLETE_BUDGET':
        resource_error = _committed_resource_error(replay_run)
        if not resource_error or resource_error != context.get('replay_resource_error') or (replay_run/'result.json').exists():
            raise ValueError(f'Replay budget verdict lacks an underlying exception record: {replay_run}')
        return
    replay_result = replay_run/'result.json'
    replay = read_json(replay_result)
    _check_replay_source_digest(replay,context['execution_sha256'],replay_result,
                                allow_legacy=allow_legacy_replay_without_digest)
    provenance = read_json(execution/'provenance.json')
    tolerance = provenance['profile']['replay_state_atol']
    differences = replay['replay']
    max_state_error = differences['max_state_abs']
    reported_match = max_state_error <= tolerance
    expected_status = 'REPLAY_FAILED' if not reported_match else 'REPLAY_VALID' if full_trace else 'REPLAY_PARTIAL_MATCH'
    if (replay != context['replay_report'] or replay['source_file'] != trace.name
            or Path(replay['source']).resolve() != execution.resolve() or replay['passed'] != reported_match
            or replay_status != expected_status or differences['steps'] != steps
            or not np.isfinite(max_state_error) or max_state_error < 0
            or replay['model_hash'] != provenance['execution_model_hash'] or replay['passed'] != (unit['status'] == 'PASSED')
            or differences['state_restore_calls'] != 1 or differences['per_frame_state_injection']):
        raise ValueError(f'Independent replay verdict is not bound to the original applied inputs: {replay_run}')


def audit_replay(work):
    output=work.output/'executions/test96'
    manifest_file=output/'manifest.json'
    manifest=read_json(manifest_file)
    comparison = work.output/'benchmarks/test96/comparison.json'
    options = output/'execution_config.json'
    check_digest(comparison, manifest['comparison_sha256'])
    check_digest(options, manifest['execution_config_sha256'])
    frozen_attempts = [(case['id'], method, case['arms'][method]['run'], case['arms'][method]['selection'])
                       for case in read_json(comparison)['cases'] for method in case['order']]
    actual_attempts = [(row['id'], row['method'], row['planning_run'], row['selected']) for row in manifest['attempts']]
    if (actual_attempts != frozen_attempts or len(actual_attempts) != 576
            or len({(task, method) for task, method, _, _ in actual_attempts}) != 576):
        raise ValueError('Native execution diverged from the frozen Test96 requests or their original selections')
    if manifest['method_task_groups'] != len(actual_attempts):
        raise ValueError('Native execution request count changed')
    requests=0
    methods={}
    for row in manifest['attempts']:
        context=row['result']
        folder = output/row['id']/row['method']
        if read_json(folder/'execution_attempt.json') != row:
            raise ValueError(f'Native execution summary differs from its committed attempt: {folder}')
        _audit_native_attempt(folder, _runtime_path(folder, work.output), row, options)
        if row['selected'] is not None:
            requests+=1
        counts=methods.setdefault(row['method'],dict(plan=Counter(),execution=Counter(),replay=Counter()))
        for phase,key in [('plan','plan_status'),('execution','execution_status'),('replay','replay_status')]:
            counts[phase][context[key]]+=1
    if requests!=manifest['native_requests']:
        raise ValueError('Native replay denominator changed')
    report=output/'replay_report.json'
    _write_frozen(report,dict(manifest_sha256=digest(manifest_file),requested=requests,
                             counts=methods,all_method_task_groups=manifest['method_task_groups']))
    return done([report], '规划通过、原生执行和独立重放分开计数并与原始记录核对')


def _plot_saved_candidate(stage, problem_file, target, *, candidate_file=None):
    from ffgd_v2_paper import _figure_settings

    if candidate_file is None:
        if stage['run'] is None:
            return []
        run = Path(stage['run'])
        choices = sorted(run.glob('candidate_*/candidate.npz'))
        if not choices:
            return []
        candidate_file = run/f"candidate_{stage['selection']:03d}/candidate.npz" if stage['selection'] is not None else choices[0]
    duration=read_json(problem_file)['task']['duration']
    with np.load(candidate_file,allow_pickle=False) as arrays:
        control=arrays['control']
    times=np.linspace(0.,duration,240)
    q=basis(len(control),times,duration)@control
    plt=_figure_settings()
    figure,axes=plt.subplots(2,1,sharex=True,figsize=(6,4),layout='constrained')
    axes[0].plot(times,q[:,:10],linewidth=.8)
    axes[0].set_ylabel('Continuum coordinates (rad)')
    axes[1].plot(times,q[:,10:],linewidth=.8)
    axes[1].set(xlabel='Time (s)',ylabel='Rigid coordinates (rad)')
    figure.suptitle('Saved planning candidate')
    target.mkdir(parents=True,exist_ok=True)
    file=target/'planned_joint_motion.pdf'
    figure.savefig(file)
    plt.close(figure)
    return [file]


def _interrupted_application_source(run, attempts, planning_file, problem_file, submitted, snapshot, source):
    attempt = run.parent.parent
    terminal_file = attempt/'terminal_failure.json'
    manifest_file, submitted_file = run/'manifest.json', run/'submitted_problem.json'
    planning_manifest_file = run/'planning_manifest.json'
    if attempt not in attempts or any(not path.is_file() for path in (terminal_file, manifest_file, submitted_file, planning_manifest_file)):
        raise ValueError(f'Interrupted application trajectory lacks its original request receipts: {run}')
    terminal, manifest = read_json(terminal_file), read_json(manifest_file)
    planning_manifest = read_json(planning_manifest_file)
    command = ['-m','ffgd.cli','plan','--config',str(planning_file),'--task',str(problem_file)]
    outcome = terminal['outcome']
    if (outcome != attempts[attempt] or outcome['run'] is not None or outcome['exit_code'] & 0xFFFFFFFF not in (0xC0000005, 124)
            or manifest.get('end') is not None or terminal['command'] != manifest['command']
            or manifest['command'][1:] != command or manifest['source_hash'] != source
            or read_json(submitted_file) != submitted
            or planning_manifest['initial_state_hash'] != sha256(snapshot.state.tobytes()).hexdigest()
            or planning_manifest['robot_model_hash'] != snapshot.model_hash):
        raise ValueError(f'Interrupted application trajectory is bound to a different request: {run}')
    return {str(path):digest(path) for path in (terminal_file, manifest_file, submitted_file, planning_manifest_file, planning_file)}


def _application_resource_block(records, trajectories):
    resource_statuses = {'PROCESS_TIMEOUT', 'NATIVE_PROCESS_FAILED', 'NOT_RUN_BUDGET_EXHAUSTED'}
    resource_errors = {'PLANNING_WALL_BUDGET_EXHAUSTED', 'RESOURCE_WALL_BUDGET_EXHAUSTED', 'RESOURCE_MEMORY_BUDGET_EXHAUSTED'}
    return not trajectories and bool(records) and all(
        row['status'] in resource_statuses
        or (row['status'] == 'INCOMPLETE_BUDGET' and row.get('status_detail') in resource_errors)
        for row in records
    )


def _application_trajectory_evidence(stage, runtime, problem_file, *, planning_file, source):
    from ..problem_io import load_problem

    interrupted = stage['run'] is None
    runs = sorted(runtime.glob('attempt_*/runs/*')) if interrupted else [Path(stage['run'])]
    attempts = {runtime/f'attempt_{index}':row for index,row in enumerate(stage.get('runtime_attempts', []),1)}
    registered_seeds = {row['candidate_index']:row['seed'] for row in stage['records']}
    trajectories, incomplete = [], []
    sources = {}
    archives = [(run, sorted(run.glob('candidate_*/candidate.npz'))) for run in runs]
    if any(files for _,files in archives):
        _, snapshot, task, submitted = load_problem(problem_file)
        if 'snapshot_file' in submitted['initial']:
            initial_file = problem_file.parent/submitted['initial']['snapshot_file']
            sources[str(initial_file)] = digest(initial_file)
    for run, files in archives:
        if files and interrupted:
            sources.update(_interrupted_application_source(run, attempts, planning_file, problem_file, submitted, snapshot, source))
        for file in files:
            record = dict(path=str(file), sha256=digest(file))
            try:
                with np.load(file, allow_pickle=False) as arrays:
                    candidate = Candidate(arrays['control'], float(arrays['duration']), int(arrays['seed']))
                    initial_state, mask, model_hash = arrays['initial_state'], int(arrays['mask']), str(arrays['model_hash'])
            except (BadZipFile, EOFError, KeyError, OSError, ValueError):
                if not interrupted:
                    raise
                incomplete.append(record)
                continue
            candidate_receipt = file.with_name('candidate.json')
            row = read_json(candidate_receipt)
            if (candidate.control.shape != (24, 17) or candidate.duration != task.duration
                    or candidate.seed != registered_seeds.get(row['index']) or candidate.seed != row['seed']
                    or file.parent.name != f"candidate_{row['index']:03d}"
                    or row.get('identity',candidate.identity) != candidate.identity
                    or not np.array_equal(initial_state,snapshot.state) or mask != snapshot.mask or model_hash != snapshot.model_hash):
                raise ValueError(f'Application trajectory differs from its registered public request: {file}')
            sources[str(candidate_receipt)] = digest(candidate_receipt)
            trajectories.append(dict(record, candidate_hash=candidate.identity, seed=candidate.seed))
    blocked = _application_resource_block(stage['records'], trajectories)
    return dict(complete=trajectories, incomplete=incomplete, resource_block_before_trajectory=blocked,
                source_artifacts_sha256=sources)


_APPLICATION_NAMES = {'T62':'rigid_approach', 'T63':'continuum_waypoints', 'T64':'cooperative'}


def _application_directory(root, revision):
    if type(revision) is not int or revision < 0:
        raise ValueError('Application retry revision must be a nonnegative integer')
    return root if revision == 0 else root/'retries'/f'retry_{revision:03d}'


def _application_resource_result(result):
    trajectory, planning = result.get('trajectory_evidence', {}), result.get('planning', {})
    return (result.get('native_outcomes', {}).get('plan_status') == 'BLOCKED_BEFORE_TRAJECTORY'
            and trajectory.get('resource_block_before_trajectory') is True and trajectory.get('complete') == []
            and 'selection' in planning and planning['selection'] is None
            and _application_resource_block(planning.get('records', []), trajectory['complete']))


def application_resource_receipt(output, task, revision):
    """Locate a committed pre-trajectory resource block eligible for explicit retry."""
    if task not in _APPLICATION_NAMES:
        return None
    name = _APPLICATION_NAMES[task]
    root = Path(output)/'executions/applications'/name
    report = _application_directory(root, revision)/'result.json'
    if not report.is_file():
        return None
    result = read_json(report)
    if (result.get('application') != name or result.get('application_retry',0) != revision
            or not _application_resource_result(result)):
        return None
    protocol = result.get('application_protocol')
    if revision and protocol is None:
        return None
    if protocol is not None:
        file = root/'protocol.json'
        if Path(protocol['path']).resolve() != file.resolve():
            return None
        check_digest(file,protocol['sha256'])
    if revision:
        previous = result.get('previous_result')
        path = _application_directory(root,revision-1)/'result.json'
        if previous is None or Path(previous['path']).resolve() != path.resolve():
            return None
        check_digest(path,previous['sha256'])
    return report


def _check_legacy_application(root, old, name, problem, fixture, plan, source):
    """Bind an old canonical result without rewriting its receipt."""
    if (old['application'] != name or Path(old['public_problem']).resolve() != problem.resolve()
            or old['problem_sha256'] != digest(problem) or old['fixture'] != fixture
            or read_json(root/'planning/plan.json') != plan
            or [row['seed'] for row in old['planning']['records']] != plan['budget']['seeds']):
        raise ValueError(f'Legacy application inputs differ from the frozen request: {root}')
    run = old['planning']['run']
    if run is not None:
        archive = Path(run)
        if (read_json(archive/'manifest.json')['source_hash'] != source
                or read_json(archive/'planning_manifest.json')['profile'] != read_json(plan['profile'])):
            raise ValueError(f'Legacy application source or numerical profile has changed: {archive}')


def _finish_application(work, name, output, report, result):
    from ffgd_v2_render import check_recorded_render
    from .spec_reporting import write_application_recovery_supplement

    blocked = _application_resource_result(result)
    if result['native_outcomes']['plan_status'] == 'BLOCKED_BEFORE_TRAJECTORY' and not blocked:
        raise ValueError(f'Application result lacks typed resource-block evidence: {report}')
    visuals = [] if blocked else [Path(path) for path in result['visualizations']]
    check_recorded_render(visuals,result['native_outcomes'])
    supplement = write_application_recovery_supplement(work, name, output)
    if blocked:
        statuses = dict(Counter(row['status'] for row in result['planning']['records']))
        extra = '' if supplement is None else f' 补充证据 {supplement}'
        raise BlockedWork(f'{name} 在生成任何完整轨迹前遇到资源或进程限制 {statuses}。证据 {report}{extra}')
    files = [report, *visuals]
    if supplement is not None:
        files.append(supplement)
    return done(files,f'{name} 已记录公开任务、实际规划、执行与重放状态')


def _application(work, name):
    from ffgd_v2_applications import _prepare_admitted, _prepare_capture
    from ffgd_v2_guidance_ablation import run_budgeted_case
    from ffgd_v2_render import render_saved_execution
    from ffgd_v2_test96 import _training_start_positions

    torch.set_num_threads(1)
    revision = getattr(work,'application_retry',0)
    root = work.output/'executions/applications'/name
    output = _application_directory(root,revision)
    protocol = root/'protocol.json'
    previous = None
    if revision:
        task = next(key for key,value in _APPLICATION_NAMES.items() if value == name)
        prior_report = application_resource_receipt(work.output,task,revision-1)
        if prior_report is None:
            raise ValueError(f'Application retry requires a prior pre-trajectory resource block: {output}')
        previous = dict(path=str(prior_report),sha256=digest(prior_report))
    if protocol.is_file():
        frozen_input = read_json(protocol)
        if frozen_input['schema'] != 'ffgd_application_protocol_v2' or frozen_input['application'] != name:
            raise ValueError(f'Unregistered application input protocol: {protocol}')
        for file, expected in frozen_input['file_sha256'].items():
            check_digest(file, expected)
    directory,_,freeze_file,freeze,plan,backend,policy=_study(work)
    settings_file = work.root/'configs/ffgd/v2/applications.json'
    settings=read_json(settings_file)
    seed_task=root/'fixture'
    if name=='rigid_approach':
        problem,task_metadata=_prepare_capture(work.root,settings,seed_task)
    else:
        task_spec=('continuum_seven',0) if name=='continuum_waypoints' else ('hybrid_coordination',7)
        _,labels=_dataset_files(work.output/'datasets')
        excluded=np.vstack((_training_start_positions(labels),_exclude_holdout(directory/'frozen/manifest.json')))
        generator=dict(read_json(work.root/work.config['dataset_config']),stationary_start=True)
        problem,task_metadata=_prepare_admitted(seed_task,*task_spec,generator,read_json(plan['profile']),excluded,settings)
    reference=root/'public_hint.json'
    reference_receipt(problem,reference,policy)
    plan.update(total_physical_budget=settings['application_physical_budget'],detailed_diagnostics=False,
                public_hint_receipt=dict(path=str(reference),sha256=digest(reference),strategy='PRIMARY'))
    projected = name in ('rigid_approach', 'continuum_waypoints')
    if projected:
        plan['condition_task_view'] = 'terminal_pair'
    plan['budget'].update(seeds=settings['candidate_seeds'],max_wall_seconds=settings['max_application_wall_seconds'])
    plan['budget']['sampling']['guide_steps']=settings['application_physical_budget']['gradient_evaluations']
    execution_config = work.output/'executions/test96/execution_config.json'
    checkpoint = Path(plan['checkpoint'])
    assets = [problem,reference,settings_file,freeze_file,checkpoint,checkpoint.with_suffix('.identity.json'),
              Path(plan['profile']),execution_config]
    initial_asset = read_json(problem)['initial'].get('snapshot_file')
    if initial_asset is not None:
        assets.append(problem.parent/initial_asset)
    inputs = {str(path):digest(path) for path in assets}
    original = root/'result.json'
    if not protocol.is_file() and original.is_file():
        _check_legacy_application(root,read_json(original),name,problem,task_metadata,plan,freeze['head_sha256'])
    _write_frozen(protocol,dict(schema='ffgd_application_protocol_v2',application=name,fixture=task_metadata,
                                planner_source_sha256=freeze['head_sha256'],file_sha256=inputs,planning_configuration=plan))
    protocol_ref = dict(path=str(protocol),sha256=digest(protocol))
    report=output/'result.json'
    if report.is_file():
        result = read_json(report)
        recorded_protocol = result.get('application_protocol')
        if recorded_protocol is None and revision == 0:
            _check_legacy_application(root,result,name,problem,task_metadata,plan,freeze['head_sha256'])
        elif (result.get('application') != name or result.get('application_retry') != revision
              or recorded_protocol != protocol_ref or result.get('previous_result') != previous):
            raise ValueError(f'Application result differs from its frozen revision: {report}')
        return _finish_application(work,name,output,report,result)
    planning_folder = output/'planning'
    planning_runtime = _runtime_path(planning_folder, work.output)
    stage=run_budgeted_case(planning_folder,problem,'GUIDED_DIFFUSION',plan,backend,freeze['head_sha256'],
                            runtime_root=planning_runtime)
    trajectory_evidence = _application_trajectory_evidence(stage, planning_runtime, problem,
                                                          planning_file=planning_folder/'plan.json', source=freeze['head_sha256'])
    stage = dict(stage,run_files={**stage.get('run_files',{}), **inputs, str(protocol):protocol_ref['sha256'],
                                 **trajectory_evidence['source_artifacts_sha256']})
    condition = dict(requested_view='terminal_pair' if projected else 'full_task')
    if stage['run'] is not None:
        manifest_file = Path(stage['run'])/'planning_manifest.json'
        observed = read_json(manifest_file).get('network_task_view')
        if projected and (observed is None or observed['name'] != condition['requested_view']):
            raise ValueError(f'Application network task view differs from its protocol: {manifest_file}')
        condition.update(planning_manifest_sha256=digest(manifest_file), observed=observed)
    actual=_execution_result(output/'closed_loop', stage, execution_config, backend,
                             campaign_output=work.output)
    blocked = trajectory_evidence['resource_block_before_trajectory']
    if blocked:
        actual['plan_status'] = 'BLOCKED_BEFORE_TRAJECTORY'
    visuals=[]
    trace = actual.get('recorded_trace')
    if actual.get('execution_run') and trace and (actual.get('execution_steps') or 0) > 0:
        if trace not in ('execution.npz','execution_partial.npz'):
            raise ValueError(f'Unknown application execution trace: {trace}')
        run=Path(actual['execution_run'])
        check_digest(run/trace,actual['execution_sha256'])
        visuals=render_saved_execution(run,output/'visualization',recorded_trace=trace)
    if not visuals:
        saved = trajectory_evidence['complete']
        if saved:
            candidate_file = None if stage['selection'] is not None else Path(saved[0]['path'])
            visuals=_plot_saved_candidate(stage,problem,output/'visualization',candidate_file=candidate_file)
    result = dict(application=name,application_retry=revision,application_protocol=protocol_ref,previous_result=previous,
                  public_problem=str(problem),problem_sha256=inputs[str(problem)],fixture=task_metadata,
                  planning=stage,network_condition=condition,native_outcomes=actual,visualizations=[str(file) for file in visuals],
                  planning_runtime=str(planning_runtime),trajectory_evidence=trajectory_evidence,
                  trained_on_waypoint_extensions=False,unsegmented_joint_spline=True,contact_model='NONE')
    _write_frozen(report,result)
    return _finish_application(work,name,output,report,result)


def run_approach(work):
    return _application(work,'rigid_approach')


def run_waypoints(work):
    return _application(work,'continuum_waypoints')


def run_cooperative(work):
    return _application(work,'cooperative')
