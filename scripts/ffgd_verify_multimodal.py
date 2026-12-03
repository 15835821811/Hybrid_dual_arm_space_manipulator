"""Build or load a motion prior and verify it through the normal FFGD CLI."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import psutil


ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _runtime_result(runtime, command):
    failed = runtime/'terminal_failure.json'
    if failed.is_file():
        receipt = read_json(failed)
        if receipt['command'] != command:
            raise ValueError(f'CLI attempt command changed during recovery: {runtime}')
        return receipt['outcome']
    completed = []
    for manifest in (runtime/'runs').glob('*/manifest.json'):
        run = read_json(manifest)
        if run['command'] == command and run.get('end') is not None:
            completed.append((manifest.parent, run))
    if len(completed) > 1:
        raise ValueError(f'Several completed CLI runs for one frozen attempt: {runtime}')
    if completed:
        folder, manifest = completed[0]
        return dict(run=str(folder),status=manifest['status'],exit_code=manifest['exit_code'],
                    elapsed_seconds=manifest['wall_seconds'])
    return None


def _verified_runtime_owner(owner, command, owner_file):
    if owner['host'] != platform.node() or owner.get('requested_command', owner['command']) != command:
        raise RuntimeError(f'CLI_OWNER_IDENTITY_AMBIGUOUS: {owner_file}')
    try:
        process = psutil.Process(owner['pid'])
        if abs(process.create_time()-owner['create_time']) >= .01 or process.cmdline() != owner['command']:
            raise RuntimeError(f'CLI_OWNER_IDENTITY_AMBIGUOUS: {owner_file}')
        return process
    except psutil.AccessDenied as error:
        raise RuntimeError(f'CLI_OWNER_IDENTITY_AMBIGUOUS: {owner_file}') from error


def _stopped_runtime_owner(runtime, command, owner_file):
    """Affirmative owner absence permits same-attempt recovery, never a kill."""
    previous = _runtime_result(runtime, command)
    if previous is not None:
        return previous
    lock = runtime/'orchestration/heavy_worker.lock'
    if lock != owner_file and lock.is_file():
        try:
            _verified_runtime_owner(read_json(lock), command, lock)
        except psutil.NoSuchProcess:
            pass
        else:
            raise RuntimeError(f'CLI_OWNER_STILL_LIVE: independent heavy worker prevents recovery: {lock}')
    return _runtime_result(runtime, command)


def _wait_for_runtime_owner(runtime, command, timeout):
    from ffgd.orchestration import atomic_json

    previous = _runtime_result(runtime, command)
    if previous is not None:
        return previous
    launches = sorted(runtime.glob('launch_*.json'), reverse=True)
    lock = runtime/'orchestration/heavy_worker.lock'
    owner_file = launches[0] if launches else lock
    if not owner_file.is_file():
        return None
    owner = read_json(owner_file)
    try:
        process = _verified_runtime_owner(owner, command, owner_file)
    except psutil.NoSuchProcess:
        return _stopped_runtime_owner(runtime, command, owner_file)
    deadline = owner.get('deadline_epoch')
    registered = owner.get('timeout_seconds')
    if deadline is not None and (not isinstance(registered, (int, float)) or registered <= 0
            or not math.isfinite(registered) or not isinstance(deadline, (int, float)) or not math.isfinite(deadline)
            or abs(deadline-owner['create_time']-registered) > .01):
        raise RuntimeError(f'CLI_RUNTIME_DEADLINE_AMBIGUOUS: {owner_file}')
    if deadline is None and timeout is None:
        raise RuntimeError(f'CLI_RUNTIME_DEADLINE_AMBIGUOUS: {owner_file}')
    remaining = None if deadline is None else max(0., deadline-time.time())
    observe_for = timeout if remaining is None else remaining if timeout is None else min(timeout, remaining)
    try:
        exit_code = process.wait(observe_for)
    except psutil.TimeoutExpired as error:
        # An observation window may be shorter than the original launch budget.
        previous = _runtime_result(runtime, command)
        if previous is not None:
            return previous
        if deadline is None:
            raise RuntimeError(f'CLI_RUNTIME_DEADLINE_AMBIGUOUS: {owner_file}; no process was terminated') from error
        if time.time() < deadline:
            raise RuntimeError(f'CLI_OBSERVATION_TIMEOUT: registered deadline has not elapsed: {owner_file}') from error
        try:
            process = _verified_runtime_owner(owner, command, owner_file)
        except psutil.NoSuchProcess:
            return _stopped_runtime_owner(runtime, command, owner_file)
        try:
            children = [(child, child.create_time(), child.cmdline()) for child in process.children(recursive=True)]
        except (psutil.NoSuchProcess, psutil.AccessDenied) as changed:
            raise RuntimeError(f'CLI_OWNER_IDENTITY_AMBIGUOUS: {owner_file}') from changed
        previous = _runtime_result(runtime, command)
        if previous is not None:
            return previous
        try:
            process = _verified_runtime_owner(owner, command, owner_file)
        except psutil.NoSuchProcess:
            return _stopped_runtime_owner(runtime, command, owner_file)
        for child, created, child_command in reversed(children):
            try:
                current_child = psutil.Process(child.pid)
                if abs(current_child.create_time()-created) >= .01 or current_child.cmdline() != child_command:
                    raise RuntimeError(f'CLI_CHILD_IDENTITY_AMBIGUOUS: {child.pid}')
                current_child.kill()
            except psutil.NoSuchProcess:
                pass
            except psutil.AccessDenied as denied:
                raise RuntimeError(f'CLI_CHILD_IDENTITY_AMBIGUOUS: {child.pid}') from denied
        try:
            process = _verified_runtime_owner(owner, command, owner_file)
            process.kill()
            process.wait(10)
        except psutil.NoSuchProcess:
            pass
        _, surviving = psutil.wait_procs([child for child, _, _ in children], timeout=10)
        if surviving:
            raise RuntimeError(f'Timed-out registered CLI still has live children: {runtime}') from error
        previous = _runtime_result(runtime, command)
        if previous is not None:
            return previous
        outcome = dict(run=None, status='PROCESS_TIMEOUT', exit_code=124,
                       error='Original registered CLI deadline exhausted during reconnect',
                       elapsed_seconds=max(0., time.time()-owner['create_time']))
        atomic_json(runtime/'terminal_failure.json', dict(command=command, outcome=outcome,
                    recovered_owner=dict(path=str(owner_file), sha256=sha256(owner_file), deadline_epoch=deadline)))
        return outcome
    previous = _runtime_result(runtime, command)
    if previous is not None:
        return previous
    if exit_code is None:
        raise RuntimeError(f'CLI_EXIT_STATUS_AMBIGUOUS: {owner_file}; no replacement was launched')
    outcome = dict(run=None, status='INCOMPLETE_RUN', exit_code=exit_code,
                   error=f'Original registered CLI exited without a committed manifest in {runtime}',
                   elapsed_seconds=max(0., time.time()-owner['create_time']))
    atomic_json(runtime/'terminal_failure.json', dict(command=command, outcome=outcome))
    return outcome


def _invoke_isolated_runtime(command, cwd, runtime, log, timeout):
    from ffgd.orchestration import atomic_json

    runtime.mkdir(parents=True,exist_ok=True)
    previous=_wait_for_runtime_owner(runtime,command,timeout)
    if previous is not None:
        return previous
    previous=_runtime_result(runtime,command)
    if previous is not None:
        return previous

    started=time.perf_counter()
    env=dict(os.environ,PYTHONUTF8='1',OPENBLAS_NUM_THREADS='1',FFGD_CAMPAIGN_ARTIFACTS=str(runtime))
    with log.open('ab') as stream:
        with subprocess.Popen(command,cwd=cwd,env=env,stdout=stream,stderr=subprocess.STDOUT) as process:
            try:
                owner=psutil.Process(process.pid)
                created=owner.create_time()
                atomic_json(runtime/f'launch_{time.time_ns()}.json',dict(pid=owner.pid,host=platform.node(),
                            create_time=created,command=owner.cmdline(),requested_command=command,
                            timeout_seconds=timeout, deadline_epoch=None if timeout is None else created+timeout))
            except psutil.NoSuchProcess:
                pass
            try:
                exit_code=process.wait(timeout)
            except subprocess.TimeoutExpired as error:
                try:
                    children=psutil.Process(process.pid).children(recursive=True)
                except psutil.NoSuchProcess:
                    children=[]
                for child in reversed(children):
                    try:
                        child.kill()
                    except psutil.NoSuchProcess:
                        pass
                process.kill()
                process.wait()
                _,surviving=psutil.wait_procs(children,timeout=10)
                if surviving:
                    raise RuntimeError(f'Timed-out CLI still has live children: {runtime}') from error
                observed = _runtime_result(runtime, command)
                if observed is not None:
                    return observed
                outcome = dict(run=None, status='PROCESS_TIMEOUT', exit_code=124, error=str(error),
                               elapsed_seconds=time.perf_counter()-started)
                atomic_json(runtime/'terminal_failure.json', dict(command=command, outcome=outcome))
                return outcome
    observed=_runtime_result(runtime,command)
    if observed is not None:
        return observed
    outcome = dict(run=None, status='INCOMPLETE_RUN', exit_code=exit_code,
                   error=f'No committed CLI manifest in {runtime}',elapsed_seconds=time.perf_counter()-started)
    atomic_json(runtime/'terminal_failure.json', dict(command=command, outcome=outcome))
    return outcome


def invoke_cli(output, name, *args, cwd=ROOT, timeout=None, record_elapsed=False, runtime=None):
    command = [sys.executable, '-m', 'ffgd.cli', *map(str, args)]
    log = output / f'{name}.log'
    if runtime is not None:
        return _invoke_isolated_runtime(command,cwd,runtime,log,timeout)
    started = time.perf_counter()
    try:
        process = subprocess.run(command, cwd=cwd, capture_output=True, encoding='utf-8', errors='replace', timeout=timeout,
                                 env=dict(os.environ, PYTHONUTF8='1', OPENBLAS_NUM_THREADS='1'))
    except subprocess.TimeoutExpired as error:
        log.write_bytes((error.stdout or b'') + b'\n' + (error.stderr or b'') + f'\n{error}\n'.encode('utf-8'))
        return dict(run=None, status='PROCESS_TIMEOUT', exit_code=124,
                    error=str(error), elapsed_seconds=time.perf_counter() - started)
    elapsed = dict(elapsed_seconds=time.perf_counter() - started) if record_elapsed else {}
    log.write_text(process.stdout + '\n' + process.stderr, encoding='utf-8')
    try:
        manifest = json.loads(process.stdout[process.stdout.rfind('\n{') + 1:])
        return dict(run=manifest['run'], status=manifest['status'], exit_code=process.returncode, **elapsed)
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        return dict(run=None, status='INCOMPLETE_RUN', exit_code=process.returncode, error=str(error), **elapsed)


def metrics(row, phase):
    report = row.get('validation', {})
    knots = report.get('task_errors', [])
    intervals = report.get('interval_errors', [])
    terminal = [item for item in knots if item['time'] == phase]
    position = [item['position_m'] for item in knots] + [item['maximum_position_m'] for item in intervals]
    rotation = [item['rotation_rad'] for item in knots] + [item['maximum_rotation_rad'] for item in intervals]
    return dict(seed=row['seed'], status=row['status'], failures=report.get('failures', []),
                max_position_mm=1000 * max(position) if position else None,
                max_rotation_deg=math.degrees(max(rotation)) if rotation else None,
                terminal_position_mm=1000 * max(item['position_m'] for item in terminal) if terminal else None,
                terminal_rotation_deg=math.degrees(max(item['rotation_rad'] for item in terminal)) if terminal else None,
                interval_position_mm=1000 * max(item['maximum_position_m'] for item in intervals) if intervals else None,
                interval_rotation_deg=math.degrees(max(item['maximum_rotation_rad'] for item in intervals)) if intervals else None,
                clearance_m=report.get('minimum_clearance'), torque_ratio=report.get('max_nominal_torque_ratio'),
                velocity_ratio=report.get('max_reference_velocity_ratio'), acceleration_ratio=report.get('max_reference_acceleration_ratio'),
                network_calls=row.get('observed_network_calls'), initial_noise_hash=row.get('initial_noise_hash'),
                nonfinal_guided_steps=row.get('nonfinal_guided_steps_consumed'), energy_evaluations=row.get('physical_energy_evaluations'),
                repair_calls=row.get('post_sampling_trajectory_repair_calls'), input_unchanged=report.get('input_unchanged'),
                wall_seconds=row.get('candidate_wall_seconds'), candidate_index=row.get('index'))


def run_case(output, task, config_path, name, duration, seeds):
    receipt = output / f'{name}.json'
    expected_steps = read_json(config_path)['budget']['sampling']['guide_steps']

    def verify_schedule(run_path):
        actual_steps = read_json(Path(run_path) / 'planning_manifest.json')['budget']['sampling']['guide_steps']
        if actual_steps != expected_steps:
            raise ValueError(f'COMPARISON_GUIDANCE_SCHEDULE_MISMATCH: {name}')

    if receipt.exists():
        outcome = read_json(receipt)
        if outcome['run'] is not None:
            verify_schedule(outcome['run'])
        return outcome
    print(f'{name}: planning {len(seeds)} candidates', flush=True)
    stage = invoke_cli(output, name, 'plan', '--task', task, '--config', config_path)
    try:
        if stage['run'] is None:
            raise FileNotFoundError(stage['error'])
        run_path = Path(stage['run'])
        result = read_json(run_path / 'planning_result.json')
        sentinel = read_json(run_path / 'architecture_sentinel.json')
        verify_schedule(run_path)
        records = [metrics(row, duration) for row in result['records']]
        if [row['seed'] for row in records] != seeds:
            raise ValueError('PLANNING_DENOMINATOR_OR_SEED_MISMATCH')
        outcome = dict(run=str(run_path), status=result['status'], exit_code=stage['exit_code'],
                       sentinel_clean=not sentinel['forbidden_calls'], selected_index=result['selected_index'], records=records)
    except (FileNotFoundError, KeyError, json.JSONDecodeError) as error:
        outcome = dict(run=None, status='INCOMPLETE_RUN', exit_code=stage['exit_code'], sentinel_clean=False,
                       selected_index=None, error=str(error), records=[metrics(dict(seed=seed, status='NOT_VERIFIED'), duration) for seed in seeds])
    write_json(receipt, outcome)
    print(f'{name}: {sum(row["status"] == "PLAN_VALID" for row in outcome["records"])}/{len(seeds)} strict passes', flush=True)
    return outcome


def verify_native(output, cases):
    records = {}
    execution_config = ROOT / 'configs/ffgd/execution_substeps_v2.json'
    for name, case in cases.items():
        plan = case['guided_multimodal']
        row = records[name] = dict(pattern=case['pattern'], planning_run=plan['run'], stages={})
        if plan['status'] != 'PLAN_VALID' or not plan['sentinel_clean'] or plan['selected_index'] is None:
            row['status'] = 'NO_VALID_PLAN'
            continue
        receipt = output / f'{name}_native.json'
        stages = read_json(receipt) if receipt.exists() else {}
        commands = (
            ('validate', lambda: ('--run', plan['run'], '--unit', plan['selected_index'])),
            ('execute', lambda: ('--run', plan['run'], '--config', execution_config)),
            ('replay', lambda: ('--run', stages['execute']['run'])),
        )
        for command, args in commands:
            if command not in stages:
                print(f'{name}: {command}', flush=True)
                stages[command] = invoke_cli(output, f'{name}_{command}', command, *args())
                write_json(receipt, stages)
            if stages[command]['exit_code'] != 0 or stages[command]['status'] != 'PASSED':
                break
        row.update(stages=stages, status='REPLAY_PASSED' if stages.get('replay', {}).get('status') == 'PASSED' else 'NATIVE_FAILED')
    result = dict(cases=records, replay_passes=sum(row['status'] == 'REPLAY_PASSED' for row in records.values()),
                  attempted=sum(bool(row['stages']) for row in records.values()))
    write_json(output / 'native_chain.json', result)
    print(f'Native execution and replay: {result["replay_passes"]}/{result["attempted"]}', flush=True)
    return result


def prepare_prior(output, workflow, dataset_run=None, holdout_run=None):
    """Use the normal data and training commands and retain their run identities."""
    configs = {key: ROOT / value for key, value in read_json(workflow).items()}
    state = ROOT / 'artifacts/ffgd/orchestration/state.json'
    if not state.is_file():
        subprocess.run([sys.executable, '-m', 'ffgd.cli', 'init'], cwd=ROOT, check=True)

    def stage(name, *arguments, required=True):
        receipt = output / f'{name}.stage.json'
        command = list(map(str, arguments))
        if receipt.is_file():
            outcome = read_json(receipt)
            if outcome['command'] != command:
                raise ValueError(f'PRIOR_STAGE_COMMAND_CHANGED: {name}')
        else:
            print(f'Prior workflow: {name}', flush=True)
            outcome = dict(invoke_cli(output, name, *arguments), command=command)
            write_json(receipt, outcome)
        if required and (outcome['status']!='PASSED' or outcome['exit_code']!=0):
            raise RuntimeError(f'PRIOR_STAGE_FAILED: {name}; see {receipt}')
        return Path(outcome['run']) if outcome['run'] else None

    holdout = Path(holdout_run).resolve(strict=True) if holdout_run else stage('build_holdout', 'data', '--config', configs['holdout_config'])
    dataset = Path(dataset_run).resolve(strict=True) if dataset_run else stage('build_dataset', 'data', '--config', configs['data_config'])
    heldout = read_json(holdout / 'holdout_manifest.json')
    data = read_json(dataset / 'dataset_manifest.json')
    if (heldout['config'] != read_json(configs['holdout_config']) or data['config'] != read_json(configs['data_config'])
            or not heldout['passed'] or not data['passed'] or heldout['source_kind']!='HELD_OUT_TASKS'
            or data['source_kind']!='FF_MODEL_PRIOR' or heldout['config']['seed']==data['config']['seed']):
        raise ValueError('PRIOR_WORKFLOW_DATA_IDENTITY_MISMATCH')
    trained = stage('train_prior', 'train', '--config', configs['training_config'], '--dataset', dataset)
    checkpoint = trained / 'best.pt'
    identity = read_json(checkpoint.with_suffix('.identity.json'))
    if identity['dataset_hash']!=data['data_hash'] or identity['sha256']!=sha256(checkpoint):
        raise ValueError('PRIOR_WORKFLOW_CHECKPOINT_IDENTITY_MISMATCH')
    checks = output / 'learning_checks.config.json'
    write_json(checks, dict(dataset=str(dataset), checkpoint=str(checkpoint), device='cpu'))
    learning = stage('learning_checks', 'learning-checks', '--config', checks, required=False)
    write_json(output / 'prior_inputs.json', dict(dataset=str(dataset), holdout=str(holdout), checkpoint=str(checkpoint),
                                                  dataset_sha256=data['data_hash'], checkpoint_sha256=identity['sha256'],
                                                  learning_check_run=str(learning) if learning else None))
    return holdout, checkpoint, configs['planning_config']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workflow', type=Path, help='data, holdout, training and planning configuration paths')
    parser.add_argument('--dataset-run', type=Path, help='reuse a completed dataset with the workflow configuration')
    parser.add_argument('--holdout', type=Path, help='directory containing the independent holdout manifest')
    parser.add_argument('--checkpoint', type=Path, help='frozen checkpoint for comparison without retraining')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, help='planning config for comparison without the workflow')
    parser.add_argument('--native', action='store_true', help='independently validate, execute, and replay the selected guided plans')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.workflow:
        if args.checkpoint or args.config:
            parser.error('--workflow selects the checkpoint and planning config')
        holdout, checkpoint, config_path = prepare_prior(output, args.workflow, args.dataset_run, args.holdout)
    else:
        if not args.holdout or not args.checkpoint or args.dataset_run:
            parser.error('use --holdout and --checkpoint or supply --workflow')
        holdout, checkpoint = args.holdout.resolve(strict=True), args.checkpoint.resolve(strict=True)
        config_path = args.config or ROOT / 'configs/ffgd/unified/plan_multimodal_alignment.json'
    manifest_path = holdout / 'holdout_manifest.json'
    manifest = read_json(manifest_path)
    if not manifest['passed'] or manifest['source_kind'] != 'HELD_OUT_TASKS':
        raise ValueError('EXPECTED_COMPLETE_HELD_OUT_TASK_SET')
    config = read_json(config_path)
    seeds = config['budget']['seeds']
    if config['budget']['sampling']['guide_steps'] <= 0:
        raise ValueError('COMPARISON_REQUIRES_ACTIVE_GUIDANCE_CONFIGURATION')
    has_legacy = bool(config.get('checkpoint'))
    protocol = dict(config=config, holdout_manifest_sha256=sha256(manifest_path),
                    checkpoint_sha256=sha256(checkpoint), baseline_sha256=sha256(ROOT / config['checkpoint']) if has_legacy else None,
                    numerical_profile_sha256=sha256(ROOT / config['profile']))
    saved = output / 'protocol.json'
    if saved.exists() and read_json(saved) != protocol:
        raise ValueError('COMPARISON_PROTOCOL_CHANGED')
    write_json(saved, protocol)
    runs = {}
    variants = ('bare_multimodal', 'bare_legacy', 'guided_multimodal') if has_legacy else ('bare_multimodal','guided_multimodal')
    for variant in variants:
        planning = deepcopy(config)
        if variant != 'bare_legacy':
            planning['checkpoint'] = str(checkpoint)
        if variant != 'guided_multimodal':
            planning['budget']['sampling']['guide_steps'] = 0
        variant_path = output / f'{variant}.config.json'
        write_json(variant_path, planning)
        for item in manifest['problems']:
            task = holdout / item['path']
            problem = read_json(task)
            snapshot = task.parent / problem['initial']['snapshot_file']
            if sha256(task) != item['sha256'] or sha256(snapshot) != item['initial_state_sha256'] or problem['split'] != 'TEST':
                raise ValueError('HOLDOUT_IDENTITY_MISMATCH')
            key = problem['id']
            case = runs.setdefault(key, dict(pattern=item['pattern'], task=str(task), duration_s=problem['task']['duration']))
            case[variant] = run_case(output, task, variant_path, f'{key}_{variant}', case['duration_s'], seeds)

    pairs = []
    for key, case in runs.items():
        bare = case['bare_multimodal']['records']
        guided = case['guided_multimodal']['records']
        for index, (new, refined) in enumerate(zip(bare, guided)):
            matched = (bool(new['initial_noise_hash']) and new['initial_noise_hash'] == refined['initial_noise_hash']
                       and new['network_calls'] == refined['network_calls'] == config['budget']['sampling']['steps'])
            architecture = (matched and all(case[k]['sentinel_clean'] for k in ('bare_multimodal', 'guided_multimodal'))
                            and refined['input_unchanged'] is True and refined['repair_calls'] == 0
                            and (refined['nonfinal_guided_steps'] or 0) > 0)
            comparison = dict(task_id=key, pattern=case['pattern'], seed=new['seed'], matched=matched,
                              guide_chain_verified=architecture, bare_multimodal=new, guided_multimodal=refined)
            if has_legacy:
                comparison['bare_legacy'] = case['bare_legacy']['records'][index]
            pairs.append(comparison)
    summary = dict(pairs=len(pairs), matched=sum(row['matched'] for row in pairs),
                   guided_chain_verified=sum(row['guide_chain_verified'] for row in pairs),
                   strict_passes={name: sum(row[name]['status'] == 'PLAN_VALID' for row in pairs) for name in variants},
                   converted_to_strict=sum(row['guide_chain_verified'] and row['bare_multimodal']['status']!='PLAN_VALID'
                                           and row['guided_multimodal']['status']=='PLAN_VALID' for row in pairs),
                   cases=runs, records=pairs)
    write_json(output / 'comparison.json', summary)
    print(json.dumps({key: value for key, value in summary.items() if key not in ('cases', 'records')}, indent=2), flush=True)
    complete = bool(pairs) and summary['matched'] == summary['pairs'] and summary['guided_chain_verified'] > 0
    if args.native:
        native = verify_native(output, runs)
        complete = complete and native['attempted'] > 0 and native['replay_passes'] == native['attempted']
    return 0 if complete else 1


if __name__ == '__main__':
    sys.exit(main())
