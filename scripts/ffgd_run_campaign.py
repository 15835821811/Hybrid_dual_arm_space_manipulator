"""Run and resume the FFGD V2 research stages with content-addressed receipts."""
import argparse
from importlib import import_module
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import psutil
from filelock import FileLock

from ffgd.orchestration import atomic_json, source_hash, utc
from ffgd.v2.history import digest, read_json, require_base


STAGES = {
    'S0': '环境与历史证据',
    'S1': '自由漂浮终点与 Hint16',
    'S2': '任务一致性条件和任务族',
    'S3': '残差扩散训练和条件消融',
    'S4': '多空间引导和时机消融',
    'S5': 'Test96、排序、执行和重放',
    'S6': '论文证据与架构审计',
    'S7': '拓展应用验证',
}
RUNNERS = {
    'S0': ('ffgd.v2.history', 'audit_stage'),
    'S1': ('ffgd_v2_hint16', 'run_hint16'),
    'S2': ('ffgd.v2.dataset', 'generate_dataset'),
    'S3': ('ffgd_v2_prior_ablation', 'run_ablation'),
    'S4': ('ffgd_v2_guidance_ablation', 'run_guidance_ablation'),
    'S5': ('ffgd_v2_test96', 'run_test96'),
    'S6': ('ffgd_v2_paper', 'run_paper'),
    'S7': ('ffgd_v2_applications', 'run_applications'),
}


def publish(state_file, tracker, state):
    state['updated_at'] = utc()
    atomic_json(state_file, state)
    lines = ['# FFGD-V2 实验执行追踪', '',
             '状态依据各阶段验收工件。', '',
             '| 阶段 | 工作 | 状态 | 已核对证据 |', '|---|---|---|---|']
    for name, label in STAGES.items():
        record = state['stages'][name]
        summary = record.get('summary', '').replace('|', '\\|')
        output = record.get('outputs', [])
        if output:
            target = Path(output[0]['path'])
            link = Path(os.path.relpath(target, tracker.parent)).as_posix()
            summary += f' [证据]({link})'
        lines.append(f'| {name} | {label} | {record["status"]} | {summary} |')
    lines.extend(('', '运行状态与精确工件哈希见 '
                   f'[campaign_state.json]({Path(os.path.relpath(state_file, tracker.parent)).as_posix()})。', ''))
    tracker.parent.mkdir(parents=True, exist_ok=True)
    temp = tracker.with_suffix('.tmp')
    temp.write_text('\n'.join(lines), encoding='utf-8')
    os.replace(temp, tracker)


def next_stage(state):
    return next((name for name in STAGES if state['stages'][name]['status'] != 'PASSED'), None)


def run(config_file, resume, through, *, wait_for_active=False, after=None):
    config = read_json(config_file)
    if config.get('schema') != 'ffgd_v2_campaign_v1':
        raise ValueError('Invalid campaign schema')
    output = (ROOT / config['output']).resolve()
    tracker = (ROOT / config['tracker']).resolve()
    if not output.is_relative_to(ROOT / 'artifacts/ffgd') or not tracker.is_relative_to(ROOT / 'paper'):
        raise ValueError('Campaign outputs must stay in the V2 worktree')
    output.mkdir(parents=True, exist_ok=True)
    state_file = output / 'campaign_state.json'
    lock = FileLock(str(output / 'campaign.lock'))
    with lock.acquire(timeout=-1 if wait_for_active else 0, poll_interval=5.):
        repo = require_base(ROOT, config)
        state = read_json(state_file) if state_file.exists() else None
        config_sha = digest(config_file)
        if after is not None and (state is None or state['stages'][after]['status'] != 'PASSED'):
            print(f'{after} has no completed receipt. Review the campaign state at {state_file}', flush=True)
            return 3
        if state is not None:
            if not resume:
                raise ValueError('Existing campaign requires --resume')
            if state['config_sha256'] != config_sha or state['repository']['base_commit'] != repo['base_commit']:
                raise ValueError('Campaign configuration or baseline has changed')
            for record in state['stages'].values():
                if record['status'] == 'PASSED':
                    for output_file in record['outputs']:
                        if digest(output_file['path']) != output_file['sha256']:
                            raise ValueError('Committed phase evidence changed on resume: ' + output_file['path'])
        else:
            state = dict(schema='ffgd_v2_state_v1', config_sha256=config_sha, repository=repo,
                         stages={name: dict(status='NOT_STARTED', attempt=0) for name in STAGES})
        state['next_stage'] = next_stage(state)
        publish(state_file, tracker, state)
        for name in STAGES:
            if tuple(STAGES).index(name) > tuple(STAGES).index(through):
                break
            phase = state['stages'][name]
            if phase['status'] == 'PASSED':
                continue
            if phase['status'] == 'FUSE_STOPPED':
                print(f'{name} fused: {phase["summary"]}', flush=True)
                return 2
            if name not in RUNNERS:
                print(f'{name} implementation pending. Resume state: {state_file}', flush=True)
                return 3
            repo = require_base(ROOT, config)
            phase['attempt'] += 1
            attempt = output / name / f'attempt_{phase["attempt"]:03d}'
            attempt.mkdir(parents=True, exist_ok=False)
            for stale in ('finished_at', 'failure_log', 'summary', 'progress'):
                phase.pop(stale, None)
            process = psutil.Process()
            phase.update(status='RUNNING', started_at=utc(), git_head=repo['head'],
                         config_sha256=config_sha, source_sha256=source_hash(), output=str(attempt),
                         worker=dict(pid=process.pid, create_time=process.create_time()))
            publish(state_file, tracker, state)
            begin = time.perf_counter()

            def record_progress(progress):
                phase['progress'] = progress
                publish(state_file, tracker, state)

            module, entry = RUNNERS[name]
            try:
                receipt = getattr(import_module(module), entry)(ROOT, attempt, config, record_progress)
                if receipt['status'] not in ('PASSED', 'FUSE_STOPPED', 'FAILED_NEEDS_FIX'):
                    raise ValueError(f'Unknown stage status {receipt["status"]}')
                phase.update(receipt, outputs=[dict(path=str(path), sha256=digest(path))
                                               for path in receipt['outputs']])
            except Exception as error:
                error_log = attempt / 'error.txt'
                error_log.write_text(traceback.format_exc(), encoding='utf-8')
                phase.update(status='FAILED_NEEDS_FIX', failure_log=str(error_log), summary=str(error))
                raise
            finally:
                phase.update(finished_at=utc(), wall_seconds=time.perf_counter()-begin, worker=None)
                state['next_stage'] = next_stage(state)
                publish(state_file, tracker, state)
            print(f'{name} {phase["status"]} {phase["wall_seconds"]:.1f}s', flush=True)
            if phase['status'] == 'FUSE_STOPPED':
                return 2
            if phase['status'] == 'FAILED_NEEDS_FIX':
                return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--through', default='S7')
    parser.add_argument('--wait-for-active', action='store_true')
    parser.add_argument('--after', help='continue only when this predecessor has a passing receipt')
    parser.add_argument('--validate-config', action='store_true')
    parser.add_argument('--retry-application', choices=('T62', 'T63', 'T64'), action='append',
                        help='explicitly retry one resource-blocked application on --resume')
    args = parser.parse_args()
    if args.retry_application and (len(args.retry_application) != 1 or not args.resume or args.validate_config):
        parser.error('--retry-application requires --resume, exactly one application, and no --validate-config')
    retry_application = None if args.retry_application is None else args.retry_application[0]
    path=args.config.resolve()
    if read_json(path).get('schema') == 'ffgd_v2_campaign_v1':
        if retry_application is not None or args.validate_config or args.through not in STAGES or (args.after is not None and args.after not in STAGES):
            parser.error('archived campaign expects phase names S0–S7')
        return run(path,args.resume,args.through,wait_for_active=args.wait_for_active,after=args.after)
    from ffgd.v2.campaign import DEPENDENCIES,HANDLERS,STAGES as SPEC_STAGES,TASKS,run_units,synchronize_docs,validate_config
    config, repository = validate_config(ROOT,path)
    if args.validate_config:
        print(f"{config['campaign_id']} validated {len(TASKS)} task IDs",flush=True)
        return 0
    through=SPEC_STAGES[args.through][-1] if args.through in SPEC_STAGES else args.through
    after=SPEC_STAGES[args.after][-1] if args.after in SPEC_STAGES else args.after
    if through not in TASKS or (after is not None and after not in TASKS):
        parser.error('unknown campaign phase or task ID')
    return run_units(ROOT,ROOT/config['output'],path,config,TASKS,DEPENDENCIES,HANDLERS,resume=args.resume,
                     through=through,after=after,wait_for_active=args.wait_for_active,
                     sync=synchronize_docs,repository=repository,retry_application=retry_application)


if __name__ == '__main__':
    raise SystemExit(main())
