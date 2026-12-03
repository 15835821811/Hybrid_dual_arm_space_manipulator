"""Persist task receipts before advancing the FFGD specification campaign."""
from dataclasses import dataclass
from importlib import import_module
import hashlib
import os
from pathlib import Path
import re
import sys
import time
import traceback

from filelock import FileLock
import psutil

from ..orchestration import atomic_json, utc
from .history import digest, read_json, require_base


STAGES = {
    'S0': ('T00', 'T01', 'T02', 'T03', 'T04', 'T05'),
    'S1': ('T10', 'T11', 'T12', 'T13', 'T14', 'T15'),
    'S2': ('T20', 'T21', 'T22', 'T23', 'T24', 'T25', 'T26'),
    'S3': ('T30', 'T31', 'T32', 'T33', 'T34'),
    'S4': ('T40', 'T41', 'T42', 'T43', 'T44', 'T45', 'T46'),
    'S5': ('T50', 'T51', 'T52', 'T53', 'T54', 'T55'),
    'S6': ('T60', 'T61', 'T62', 'T63', 'T64'),
    'S7': ('T70', 'T71', 'T72', 'T73', 'T74'),
}
APPLICATION_TASKS = ('T62', 'T63', 'T64')
TASKS = tuple(task for tasks in STAGES.values() for task in tasks)
HANDLERS = {
    task: ('ffgd.v2.spec_baseline', name) for task, name in zip(STAGES['S0'], (
        'record_baseline', 'verify_environment', 'verify_regressions', 'verify_entry',
        'verify_resume', 'freeze_initial_protocol'))
}
HANDLERS.update({task: ('ffgd.v2.spec_hint16', name) for task, name in zip(STAGES['S1'], (
    'verify_endpoint', 'calibrate_endpoint', 'freeze_hint_tasks', 'compare_hints', 'analyze_hints', 'choose_endpoint'))})
HANDLERS.update({task: ('ffgd.v2.spec_dataset', name) for task, name in zip(STAGES['S2'], (
    'verify_condition_schema', 'generate_smoke_families', 'audit_modes', 'freeze_dataset', 'generate_registered_dataset',
    'audit_dataset', 'verify_dataset_loader'))})
HANDLERS.update({task: ('ffgd.v2.spec_training', name) for task, name in zip(STAGES['S3'], (
    'verify_residual_space', 'register_training', 'train_ablations', 'compare_conditions', 'train_main_model'))})
HANDLERS.update({task: ('ffgd.v2.spec_guidance', name) for task, name in zip(STAGES['S4'], (
    'verify_update', 'verify_mechanisms', 'compare_guidance', 'audit_baselines', 'calibrate_physics',
    'audit_selection', 'freeze_formal_plan'))})
HANDLERS.update({task: ('ffgd.v2.spec_test96', name) for task, name in zip(STAGES['S5'], (
    'freeze_suite', 'run_suite', 'audit_suite', 'analyze_suite', 'compare_budgets', 'report_suite'))})
HANDLERS.update({task: ('ffgd.v2.spec_execution', name) for task, name in zip(STAGES['S6'], (
    'execute_suite', 'audit_replay', 'run_approach', 'run_waypoints', 'run_cooperative'))})
HANDLERS.update({task: ('ffgd.v2.spec_reporting', name) for task, name in zip(STAGES['S7'], (
    'make_figures', 'render_manuscript', 'verify_reproduction', 'index_artifacts', 'close_campaign'))})
DEPENDENCIES = {task: (() if index == 0 else (TASKS[index-1],)) for index, task in enumerate(TASKS)}
DEPENDENCIES.update(T01=(), T02=('T00','T01'), T03=('T00','T01'), T05=('T02','T04'),
                    T44=('T40',), T45=('T40',), T46=('T42','T43','T44','T45'),
                    T50=('T42','T43','T44','T45'),
                    T62=('T61',), T63=('T61',), T64=('T61',), T70=('T55','T61'))


class ProcessFailure(RuntimeError):
    """A recorded infrastructure failure whose work unit can be retried."""


class BlockedWork(RuntimeError):
    """A genuine prerequisite or resource block with a reproducible command."""


@dataclass
class Work:
    root: Path
    output: Path
    config_file: Path
    config: dict
    task: str
    attempt: int
    log_dir: Path
    progress: callable
    supports_partial_finalization: bool = True
    application_retry: int = 0

    def __post_init__(self):
        if type(self.application_retry) is not int or self.application_retry < 0:
            raise ValueError('application_retry must be a nonnegative integer')


def done(files, summary, **measurements):
    return dict(outputs=tuple(Path(file).resolve() for file in files), summary=summary,
                measurements=measurements)


def _atomic_text(path, text):
    temporary = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temporary.write_text(text, encoding='utf-8')
    os.replace(temporary, path)


def _section(text, number, body):
    pattern = rf'(?ms)^## {number}\..*?(?=^## [0-9]+\.|\Z)'
    updated, count = re.subn(pattern, lambda _: body.rstrip()+'\n\n', text)
    if count != 1:
        raise ValueError(f'status.md must define one section {number}')
    return updated


def synchronize_docs(root, state):
    records = state['work_units']
    total = sum(record['status'] == 'DONE' for record in records.values())
    next_id = state['next_task']
    todo_file = root/'todo.md'
    todo = todo_file.read_text(encoding='utf-8-sig')
    for task, record in records.items():
        if record['status'] == 'DONE':
            todo = re.sub(rf'(?m)^- \[ \](?= \*\*{task}｜)', '- [x]', todo)
    if todo != todo_file.read_text(encoding='utf-8-sig'):
        _atomic_text(todo_file, todo)
    file = root/'status.md'
    value = file.read_text(encoding='utf-8-sig')
    value = re.sub(r'(?m)^> 最后更新：.*$', f"> 最后更新：{state['updated_at'][:10]} · 运行状态", value)
    header = ['## 1. 当前状态', '', '| 字段 | 实际状态 |','|---|---|',
              f"| Campaign | {state['campaign_id']} |",
              f"| 总体状态 | {state['status']} |",
              f"| 当前阶段 | {state['current_stage'] or '全部已核验'} |",
              f"| 下一任务 | {next_id or '无'} |",
              f'| 完成任务 | {total} / {len(TASKS)} |',
              f"| V1 基线 commit | {state['baseline_commit']} |",
              f"| V2 工作分支 | {state['branch']} |",
              '| 实际运行入口 | scripts/ffgd_run_campaign.py |',
              '| 机器状态文件 | [campaign_state.json](artifacts/ffgd/v2/campaign_state.json) |']
    value = _section(value,1,'\n'.join(header))
    summary = ['## 2. 阶段进度','','| 阶段 | 状态 | 完成/总数 | 最近真实证据 |','|---|---|---:|---|']
    for stage, tasks in STAGES.items():
        completed = [task for task in tasks if records[task]['status']=='DONE']
        last = records[completed[-1]] if completed else None
        outputs = [] if last is None else last['outputs']
        path = None if not outputs else Path(outputs[0]['path'])
        evidence = '—' if path is None else f"[{path.name}]({path.relative_to(root).as_posix()})"
        phase_status = 'DONE' if len(completed)==len(tasks) else (
            'BLOCKED' if any(records[task]['status']=='BLOCKED' for task in tasks) else
            'RUNNING' if any(records[task]['attempts'] for task in tasks) else 'NOT_STARTED')
        summary.append(f'| {stage} | {phase_status} | {len(completed)}/{len(tasks)} | {evidence} |')
    value = _section(value,2,'\n'.join(summary))
    workload = [('Hint16 请求候选','T13','completed_candidates',384),
                ('TRAIN 任务族','T24','completed_train_families',4096),
                ('VAL 任务族','T24','completed_val_families',512),
                ('固定 1,024 子集新模型','T32','completed_training_runs',3),
                ('完整主模型训练','T34','completed_training_runs',1),
                ('Test96 正式候选请求','T51','completed_candidates',1728),
                ('Test96 任务/方法组合','T51','completed_method_tasks',576)]
    counts = ['## 4. 运行量记录（V2）', '', '| 工作量 | 计划 | 已核验终态 | 任务 |', '|---|---:|---:|---|']
    for name, task, key, expected in workload:
        record = records[task]
        count = record.get('measurements', {}).get(key, record.get('progress', {}).get(key, 0))
        counts.append(f'| {name} | {expected:,} | {count:,} | {task} |')
    counts.extend(('', '终态包括通过、拒绝及明确的运行失败。执行与应用进度见 S6。'))
    value = _section(value,4,'\n'.join(counts))
    blockers=[(name,row) for name,row in records.items() if row['status']=='BLOCKED']
    blocker_lines=['### 已确认阻塞','']
    if blockers:
        for name,row in blockers:
            evidence=row.get('failure_log')
            link='' if evidence is None else f' [日志]({Path(evidence).relative_to(root).as_posix()})'
            blocker_lines.append(f"- {name} {row['summary']}{link}")
    else:
        blocker_lines.append('当前没有登记的阻塞。')
    value=re.sub(r'(?ms)^### 已确认阻塞\n.*?(?=^### 运行日志)',
                 lambda _: '\n'.join(blocker_lines)+'\n\n',value)
    index = value.find('\n## 6.')
    if index != -1:
        before, after = value[:index], value[index:]
        for event in state['events']:
            tag = f"<!-- {event['event_id']} -->"
            if tag not in before:
                note = event['summary'].replace('|','/').replace('\n',' ')
                before = before.rstrip() + f"\n| {event['utc']} | {event['task']} | {event['status']} | {note} | {event['next_task'] or '—'} | {tag}\n\n"
        value = before+after
    command = 'python scripts/ffgd_run_campaign.py --config configs/ffgd/v2/campaign.json --resume'
    next_line = '所有登记任务已核验。' if next_id is None else (
        f'{next_id} 仍受阻；应先处理上方记录的阻塞原因。' if records[next_id]['status']=='BLOCKED'
        else f'下一项是 {next_id}。')
    runtime = f'& "{sys.executable}" {command.split(" ", 1)[1]}'
    if os.environ.get('PYTHONPATH'):
        runtime = f"$env:PYTHONPATH = '{os.environ['PYTHONPATH']}'\n{runtime}"
    value = _section(value,6, f'## 6. 从已提交的证据接续\n\n{next_line}\n\n~~~powershell\n{runtime}\n~~~')
    if records['T74']['status']=='DONE':
        report=Path(records['T74']['outputs'][0]['path']).relative_to(root).as_posix()
        unfinished = [task for task, record in records.items() if record['status']!='DONE']
        completion = (f'{total} / {len(TASKS)} 项任务已完成。T74 结项核验报告已提交。'
                      + (f'整轮仍未完成；未完成任务：{", ".join(unfinished)}。' if unfinished else '全部登记任务已核验。'))
        supplements = []
        for task in APPLICATION_TASKS:
            row = records[task]
            for asset in row.get('outputs', []):
                path = Path(asset['path'])
                if path.name == 'delivery_supplement.json':
                    supplements.append(f'- {task} 重试 {row.get("application_retry", 0)}：'
                                       f'[恢复补充证据]({path.relative_to(root).as_posix()})')
        additional = ('\n\n既有结项报告保持原样；后续应用结果见独立补充：\n\n'+'\n'.join(supplements)) if supplements else ''
        value=_section(value,8,f'## 8. 结项状态\n\n{completion}\n\n规划、原生执行、应用和限制见 [结项报告]({report})。'+additional)
    if value != file.read_text(encoding='utf-8-sig'):
        _atomic_text(file,value)


def _same_worker(saved):
    if not saved:
        return False
    try:
        return abs(psutil.Process(saved['pid']).create_time()-saved['create_time']) < .01
    except psutil.NoSuchProcess:
        return False


def _attempt_counts():
    process = psutil.Process()
    cpu = process.cpu_times()
    return dict(pid=process.pid, create_time=process.create_time(), command=process.cmdline(),
                rss_bytes=process.memory_info().rss, cpu_user_s=cpu.user, cpu_system_s=cpu.system)


def _process_failures(record, application_retry=None):
    return sum(attempt['status']=='INTERRUPTED' or attempt.get('failure_kind')=='PROCESS'
               for attempt in record['attempts']
               if application_retry is None or attempt.get('application_retry', 0) == application_retry)


def _application_revision(record):
    revision = record.get('application_retry', 0)
    if type(revision) is not int or revision < 0:
        raise ValueError('Invalid persisted application_retry')
    return revision


def _application_resource_receipt(output, task, revision):
    from .spec_execution import application_resource_receipt
    return application_resource_receipt(output, task, revision)


def run_units(root, output, config_file, config, tasks, dependencies, handlers, *, resume, through=None,
              wait_for_active=False, after=None, sync=None, repository=None, retry_application=None):
    if retry_application is not None:
        if not resume or retry_application not in APPLICATION_TASKS or retry_application not in tasks:
            raise ValueError('An application retry requires --resume and one of T62, T63, T64')
        if through is not None and tasks.index(retry_application) > tasks.index(through):
            raise ValueError('The selected application retry is outside --through')
        if retry_application not in handlers:
            raise ValueError('The selected application retry has no registered handler')
    output.mkdir(parents=True,exist_ok=True)
    state_file=output/'campaign_state.json'
    config_hash=digest(config_file)
    lock=FileLock(str(output/'campaign.lock'))
    with lock.acquire(timeout=-1 if wait_for_active else 0,poll_interval=5.):
        if state_file.is_file():
            state=read_json(state_file)
            if not resume:
                raise ValueError('已有 campaign，请使用 --resume')
            if state['config_hash'] != config_hash:
                raise ValueError('campaign 配置已改变，请使用已冻结的配置恢复')
        else:
            if retry_application is not None:
                raise ValueError('An application retry requires an existing campaign')
            state=dict(campaign_id=config['campaign_id'], status='ACTIVE', config_hash=config_hash,
                       baseline_commit=None if repository is None else repository['base_commit'],
                       branch=None if repository is None else repository['branch'],
                       completed_tasks=[], work_units={key:dict(status='NOT_STARTED', attempts=[]) for key in tasks},
                       artifact_hashes={}, events=[])
        records=state['work_units']
        if tuple(records)!=tuple(tasks):
            raise ValueError('工作单元列表与已冻结状态不同')
        for path, expected in state['artifact_hashes'].items():
            if digest(path)!=expected:
                raise ValueError(f'已提交工件不匹配 {path}')
        for task in APPLICATION_TASKS:
            if task not in records:
                continue
            revision = _application_revision(records[task])
            requests = records[task].get('application_retry_requests', [])
            if len(requests) != revision:
                raise ValueError('Application retry counter differs from its explicit requests')
            for number, request in enumerate(requests, 1):
                if request.get('number') != number or request.get('explicit') is not True:
                    raise ValueError('Application retry authorization history is invalid')
                source = request['source_receipt']
                if digest(source['path']) != source['sha256']:
                    raise ValueError('Application retry source receipt changed')
        for task in tasks:
            record=records[task]
            if record['status']=='RUNNING':
                attempt=record['attempts'][-1]
                if _same_worker(attempt['worker']):
                    raise RuntimeError(f'{task} 的已登记进程仍在运行')
                attempt.update(status='INTERRUPTED',finished_at=utc())
                record.update(status='NOT_STARTED',summary='上一个工作进程中断，可从保留证据恢复')

        def publish(task=None):
            state['completed_tasks']=[key for key,value in records.items() if value['status']=='DONE']
            missing=[key for key in tasks if records[key]['status']!='DONE']
            blocked=[key for key in missing if records[key]['status']=='BLOCKED']
            enabled=[key for key in missing if records[key]['status']!='BLOCKED' and
                     all(records[dependency]['status']=='DONE' for dependency in dependencies[key])]
            next_task=task if task is not None else next(iter(enabled or blocked or missing),None)
            status = 'DONE' if not missing else 'BLOCKED' if not enabled and blocked else 'ACTIVE'
            state.update(status=status,next_task=next_task,updated_at=utc(),
                         current_stage=next((stage for stage, ids in STAGES.items() if next_task in ids),None))
            atomic_json(state_file,state)
            if sync is not None and task is None:
                sync(root,state)

        if after is not None and records[after]['status']!='DONE':
            print(f'{after} 尚无完成凭据',flush=True)
            return 3
        pending_application_retry = None
        if retry_application is not None:
            record = records[retry_application]
            if record['status'] != 'BLOCKED':
                raise ValueError('Only a resource-BLOCKED application can be explicitly retried; use plain --resume for an interrupted retry')
            if not all(records[key]['status'] == 'DONE' for key in dependencies[retry_application]):
                raise ValueError('The selected application retry still has unfinished dependencies')
            previous = _application_revision(record)
            if previous >= config['max_process_retries']:
                raise ValueError('The explicit application retry limit has been reached')
            source = _application_resource_receipt(output, retry_application, previous)
            if source is None:
                raise ValueError('Application retry requires a verified resource-block receipt')
            source = Path(source).resolve()
            pending_application_retry = dict(number=previous+1, explicit=True,
                                             source_receipt=dict(path=str(source), sha256=digest(source)),
                                             prior_status=record['status'], prior_summary=record.get('summary'),
                                             prior_outputs=record.get('outputs', []),
                                             prior_failure_log=record.get('failure_log'))
        publish()
        stop=len(tasks) if through is None else tasks.index(through)+1
        dispatch_order=list(tasks[:stop])
        deferred_smoke=None
        if 'T46' in dispatch_order and 'T52' in dispatch_order:
            # T46 freezes the study before its development smoke is known to pass.
            # A strict formal result can supply the missing demonstration in this run.
            deferred_smoke=dispatch_order.index('T52')+1
            dispatch_order.insert(deferred_smoke,'T46')
        incomplete_implementation=False
        failures_found=False
        for position, task in enumerate(dispatch_order):
            record=records[task]
            if position==deferred_smoke and (record['status']!='BLOCKED' or records['T52']['status']!='DONE'):
                continue
            if record['status']=='DONE' or not all(records[key]['status']=='DONE' for key in dependencies[task]):
                continue
            application_revision = _application_revision(record) if task in APPLICATION_TASKS else None
            explicit_application_retry = task == retry_application and pending_application_retry is not None
            if (task in APPLICATION_TASKS and record['status'] == 'BLOCKED' and not explicit_application_retry
                    and _application_resource_receipt(output, task, application_revision) is not None):
                continue
            if task not in handlers:
                print(f"{task} 等待接入，已提交 {len(state['completed_tasks'])}/{len(tasks)}",flush=True)
                incomplete_implementation=True
                continue
            max_attempts=1+config['max_process_retries']
            if explicit_application_retry:
                application_revision = pending_application_retry['number']
            if _process_failures(record, application_revision)>=max_attempts:
                record.update(status='BLOCKED',summary=f'{task} 的 {max_attempts} 次进程尝试均失败。核查最后一次日志及进程故障。')
                publish()
                continue
            target=handlers[task]
            action=getattr(import_module(target[0]),target[1]) if isinstance(target,tuple) else target
            while True:
                number=len(record['attempts'])+1
                log=output/'logs'/task/f'attempt_{number:03d}'
                log.mkdir(parents=True,exist_ok=True)
                inputs={'campaign':config_hash}
                for dep in dependencies[task]:
                    inputs.update({row['path']:row['sha256'] for row in records[dep]['outputs']})
                work_id=hashlib.sha256(f'{config["campaign_id"]}/{task}/{config_hash}'.encode()).hexdigest()
                attempt=dict(work_id=work_id,attempt=number,status='RUNNING',started_at=utc(),
                             worker=_attempt_counts(),inputs=inputs,log_dir=str(log))
                if task in APPLICATION_TASKS:
                    attempt['application_retry'] = application_revision
                    if pending_application_retry is not None and task == retry_application:
                        request = dict(pending_application_retry, requested_at=utc(), attempt=number)
                        record.setdefault('application_retry_requests', []).append(request)
                        record['application_retry'] = application_revision
                        pending_application_retry = None
                record.update(status='RUNNING',work_id=work_id)
                record['attempts'].append(attempt)
                publish(task)
                start=time.perf_counter()

                def progress(change):
                    record['progress']=change
                    publish(task)
                    if sync is not None and ('completed_candidates' in change or task == 'T24'):
                        sync(root,state)

                error=None
                try:
                    result=action(Work(root,output,config_file,config,task,number,log,progress,
                                       application_retry=application_revision or 0))
                    if not result['outputs']:
                        raise ValueError(f'{task} 缺少验收工件')
                    produced=[dict(path=str(file),sha256=digest(file)) for file in result['outputs']]
                    state['artifact_hashes'].update({row['path']:row['sha256'] for row in produced})
                    record.update(**result, status='DONE')
                    record['outputs']=produced
                except Exception as caught:
                    error=caught
                    failure_file=log/'error.txt'
                    failure_file.write_text(traceback.format_exc(),encoding='utf-8')
                    record.update(status='BLOCKED' if isinstance(caught,BlockedWork) else 'FAILED_NEEDS_FIX',
                                  summary=str(caught),failure_log=str(failure_file))
                attempt.update(status=record['status'], finished_at=utc(), wall_seconds=time.perf_counter()-start,
                               resources=_attempt_counts(),outputs=record.get('outputs',[]))
                if error is not None:
                    attempt['failure_log']=record['failure_log']
                    attempt['failure_kind']='PROCESS' if isinstance(error,ProcessFailure) else 'CONTRACT_OR_IMPLEMENTATION'
                following=next((key for key in tasks if records[key]['status']!='DONE'),None)
                state['events'].append(dict(event_id=f'{task}-{number}',utc=utc(),task=task,status=record['status'],
                                            summary=record['summary'],next_task=following))
                publish()
                print(f'{task} {record["status"]} {attempt["wall_seconds"]:.2f}s',flush=True)
                if isinstance(error,ProcessFailure) and _process_failures(record, application_revision)<max_attempts:
                    continue
                if error is not None and not isinstance(error,BlockedWork):
                    failures_found=True
                    print(f"{type(error).__name__}: {error}. 完整记录见 {record['failure_log']}",flush=True)
                break
        if incomplete_implementation:
            return 3
        if failures_found:
            return 1
        return 0 if all(records[key]['status']=='DONE' for key in tasks[:stop]) else 2


def validate_config(root, path):
    config=read_json(path)
    if (config.get('schema')!='ffgd_v2_spec_campaign_v1' or config.get('campaign_id')!='ffgd_v2_task_consistent'
            or config.get('max_process_retries')!=2 or config.get('output')!='artifacts/ffgd/v2'):
        raise ValueError('Invalid FFGD V2 specification campaign config')
    if config.get('stages') != {key:list(value) for key,value in STAGES.items()}:
        raise ValueError('Campaign stages differ from the specification task list')
    todo=(root/'todo.md').read_text(encoding='utf-8-sig')
    listed=tuple(re.findall(r'(?m)^- \[[ x]\] \*\*(T\d\d)｜',todo))
    if listed!=TASKS:
        raise ValueError('todo.md task list differs from the campaign')
    for name in ('spec.md','plan.md','status.md'):
        if not (root/name).is_file():
            raise FileNotFoundError(root/name)
    return config,require_base(root,config)
