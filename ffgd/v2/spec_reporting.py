"""Publish manuscript material and provenance only from completed research units."""
from collections import Counter
import os
from hashlib import sha256
from importlib.metadata import distributions, version
from math import comb
from pathlib import Path
import platform
import re
import shutil
from statistics import mean, median
import subprocess
import sys
import zipfile

import numpy as np

from ..orchestration import atomic_json
from ..contracts import Candidate
from .campaign import TASKS, _atomic_text, done
from .history import check_digest, digest, git, read_json
from .spec_dataset import _write_frozen
from .spec_execution import _execution_result, _plot_saved_candidate
from .spec_test96 import _evaluate_suite_task, _study


APPLICATION_TASKS = (('T62', 'rigid_approach'), ('T63', 'continuum_waypoints'), ('T64', 'cooperative'))
_TEST96_PAPER_FIGURES = (
    ('registered_planning', 'v2-registered-planning',
     r'Strict planning acceptance and paired effects on Test96. (a) Each method has 288 candidate requests and 96 tasks. '
     r'Incomplete verdicts remain in the request denominator. (b) Paired differences in strict candidate pass rates '
     r'with 95\% intervals from resampling tasks within strata. B4 minus B2 and B5 minus B4 are primary contrasts. '
     r'The dashed vertical line marks the practical point-estimate threshold. The joint criterion also requires '
     r'a positive interval lower bound and a Holm-adjusted $p<0.05$ for the primary contrast.'),
    ('ffgd_v2_budget', 'v2-budget',
     'Task acceptance as a function of cumulative physical charges and planning time on Test96. '
     'The physical curve jointly limits gradients, metric refreshes and cost evaluations. '
     'The planning clock includes equivalent public endpoint estimation and native validation.'),
    ('controlled_budget_subsets', 'v2-controlled-budgets',
     'Strict candidate acceptance (a), tasks with a strict pass (b), and limited mean time to the first strict pass (c). '
     'The 16 preregistered tasks have three paired seeds each, for 48 candidate requests per method and cap. '
     'Equal acceptance rates share marker positions in (a) and (b). '
     'At gradient cap $k$, the metric-refresh cap is $k$ and the cost-evaluation cap is $3k$. '
     'The time includes public endpoint estimation and native planning validation. '
     'Tasks without a strict pass contribute {deadline:g} s. B3 reuses the same bare candidates at all caps.'),
    ('ffgd_v2_failures', 'v2-failure-gates',
     'Recorded failure gates and unresolved statuses for Test96 candidate requests. A candidate can contribute '
     'to multiple gates. Unresolved requests with empty gate lists appear under their terminal status.'),
    ('ffgd_v2_pareto', 'v2-motion-quality',
     'Peak nominal torque as a percentage of the channel limit and time-averaged squared acceleration normalized to joint limits. '
     'Each method contributes its own strictly accepted Test96 candidates. '
     'Crosses mark the candidates selected after hard validation.'),
)


def _report_paths(work):
    base=work.output
    return (base/'benchmarks/test96/analysis.json',base/'benchmarks/test96/comparison.json',
            base/'benchmarks/budget/analysis.json',base/'executions/test96/manifest.json')


def _delivery_sources(root):
    files = [*root.glob('ffgd/**/*.py'), *root.glob('model_test/**/*.py'),
             *root.glob('scripts/ffgd*.py'), *root.glob('configs/ffgd/**/*.json')]
    files.extend(root/name for name in ('requirements-ffgd.txt', 'requirements-ffgd.lock', 'requirements-ffgd-gpu.lock',
                                        'spec.md', 'plan.md', 'README.md', 'AGENTS.md',
                                        'artifacts/ffgd/v2/logs/recompute_test96_statistics.py'))
    return {path.relative_to(root).as_posix(): digest(path) for path in sorted(files) if path.is_file()}


def _robot_dependency_assets(root):
    """Index the known Robot URDF and its referenced meshes without compiling it."""
    from model_test.robot_model_spec_v5 import _urdf_mesh_paths

    root = Path(root).resolve()
    urdf = root/'dual_arm_space_robot_2026/urdf/dual_arm_space_robot_2026.urdf'
    assets = {urdf, *(path.resolve() for path in _urdf_mesh_paths(urdf).values())}
    files = {str(path): digest(path) for path in sorted(assets)}
    return dict(source_root=str(root), urdf=str(urdf), asset_sha256=files,
                delivery='EXISTING_SOURCE_DIRECTORY_NOT_REPACKAGED')


def _regression_environment():
    import torch

    names = {re.sub(r'[-_.]+', '-', item.metadata['Name']).lower()
             for item in distributions() if item.metadata.get('Name')}
    packages = {name: version(name) for name in sorted(names-{'pip','setuptools','wheel'})}
    return dict(python=platform.python_version(), platform=sys.platform, architecture=platform.machine(),
                torch_runtime=str(torch.__version__), packages=packages)


def _regression_evidence(work, reproduction):
    report = work.output/'reports/regression.json'
    command = [sys.executable, '-m', 'pytest', '-q', 'ffgd/tests']
    scripts = str((work.root/'scripts').resolve())
    inputs = dict(reproduction_sha256=digest(reproduction), sources=_delivery_sources(work.root), command=command,
                  script_import_path=scripts, runtime_environment=_regression_environment())
    if report.is_file():
        saved = read_json(report)
        if saved['inputs'] != inputs or saved['exit'] != 0 or not saved['whole_suite']:
            raise ValueError(f'Completed regression receipt differs from current inputs: {report}')
        log = Path(saved['log'])
        check_digest(log, saved['log_sha256'])
        return report, log
    log = work.log_dir/'whole_suite.log'
    inherited = os.environ.get('PYTHONPATH')
    pythonpath = os.pathsep.join((scripts,inherited)) if inherited else scripts
    process = subprocess.run(command, cwd=work.root, env=dict(os.environ,PYTHONPATH=pythonpath),
                             capture_output=True, encoding='utf-8', errors='replace')
    log.write_text(process.stdout+process.stderr, encoding='utf-8')
    if process.returncode:
        raise ValueError(f'Full software regression failed: {log}')
    _write_frozen(report, dict(exit=process.returncode, tests=process.stdout.strip().splitlines()[-1],
                              command=command, log=str(log), log_sha256=digest(log), whole_suite=True,
                              reproduction_sha256=digest(reproduction), inputs=inputs))
    return report, log


def _archive_delivery_sources(root, archive, sources):
    if archive.is_file():
        with zipfile.ZipFile(archive) as saved:
            actual = {name: sha256(saved.read(name)).hexdigest() for name in saved.namelist()}
        if actual != sources:
            raise ValueError(f'Delivery source archive differs from the current source files: {archive}')
        return
    temporary = archive.with_suffix('.tmp')
    with zipfile.ZipFile(temporary, 'w', compression=zipfile.ZIP_DEFLATED) as saved:
        for relative, expected in sources.items():
            contents = (root/relative).read_bytes()
            if sha256(contents).hexdigest() != expected:
                raise ValueError(f'Delivery source changed during archiving: {relative}')
            item = zipfile.ZipInfo(relative, date_time=(1980, 1, 1, 0, 0, 0))
            item.compress_type = zipfile.ZIP_DEFLATED
            saved.writestr(item, contents)
    os.replace(temporary, archive)


def _record_asset(files, path, expected=None):
    path = Path(path).resolve()
    key = str(path)
    if key not in files:
        files[key] = digest(path)
    if expected is not None and files[key] != expected:
        raise ValueError(f'Indirect artifact hash mismatch: {path}')
    return files[key]


def _training_artifacts(receipt, files):
    row = read_json(receipt)
    _record_asset(files, receipt)
    for field in ('checkpoint', 'latest_checkpoint'):
        checkpoint = Path(row[field])
        _record_asset(files, checkpoint, row[field+'_hash'])
        identity = checkpoint.with_suffix('.identity.json')
        _record_asset(files, identity)
        if read_json(identity)['sha256'] != row[field+'_hash']:
            raise ValueError(f'Checkpoint identity disagrees with training receipt: {checkpoint}')
    config_file = Path(receipt).parent/'locked_training.json'
    _record_asset(files, config_file, row['training_config_sha256'])
    config = read_json(config_file)
    _record_asset(files, Path(config['dataset'])/'prior.npz', row['dataset_hash'])
    _record_asset(files, Path(config['dataset'])/'dataset_manifest.json')
    for path, expected in row['log_hashes'].items():
        _record_asset(files, path, expected)


def _dataset_artifacts(manifest_file, files):
    _record_asset(files, manifest_file)
    manifest = read_json(manifest_file)
    if 'training_manifest' in manifest:
        _record_asset(files, manifest['training_manifest'], manifest['training_manifest_sha256'])
    dataset = Path(manifest.get('dataset_path', Path(manifest_file).parent))
    _record_asset(files, dataset/'prior.npz', manifest['data_hash'])
    for chunk in manifest.get('chunks', []):
        if chunk['dataset_sha256'] is not None:
            _record_asset(files, Path(manifest['shard_root'])/chunk['path'], chunk['dataset_sha256'])
    for row in [*manifest.get('family_receipts', []), *manifest.get('failed_family_receipts', [])]:
        family_file = Path(row['path'])
        _record_asset(files, family_file, row['sha256'])
        family = read_json(family_file)
        if not family['kept']:
            continue
        public, offline = family_file.parent/'public', family_file.parent/'offline'
        _record_asset(files, public/'problem.json', family['public_problem_sha256'])
        _record_asset(files, public/'initial_state.npz', family['public_initial_sha256'])
        _record_asset(files, public/'hint.json', family['public_hint_sha256'])
        _record_asset(files, offline/'learning_views.npz', family['dataset_sha256'])
        _record_asset(files, offline/'anchor.json')
        _record_asset(files, offline/'anchor.npz', read_json(offline/'anchor.json')['anchor_sha256'])


def _failure_artifacts(folder, runtime, receipt_name, log_name, expected, files):
    receipt = folder/receipt_name
    terminal = runtime/'terminal_failure.json'
    for path in (receipt, folder/log_name, terminal):
        _record_asset(files, path)
    if read_json(receipt) != expected or read_json(terminal)['outcome'] != expected:
        raise ValueError(f'Process failure differs from its original receipt: {receipt}')


def _planning_artifacts(stage, files, *, request_folder=None, campaign_output=None):
    for path, expected in stage.get('run_files', {}).items():
        _record_asset(files, path, expected)
    if request_folder is not None:
        for path in request_folder.glob('attempt_*.*'):
            _record_asset(files, path)
        for name in ('plan.json', 'benchmark.json', 'run_receipt.json', 'verified_stage.json'):
            path = request_folder/name
            if path.is_file():
                _record_asset(files, path)
        plan = request_folder/'plan.json'
        reference = read_json(plan).get('public_hint_receipt') if plan.is_file() else None
        if reference is not None:
            _record_asset(files, reference['path'], reference['sha256'])
        receipt = request_folder/'run_receipt.json'
        if receipt.is_file() and read_json(receipt)['run'] != stage['run']:
            raise ValueError(f'Planning run differs from its original request receipt: {receipt}')
        verified = request_folder/'verified_stage.json'
        if verified.is_file() and read_json(verified) != stage:
            raise ValueError(f'Planning stage differs from its verified request: {verified}')
    if stage['run'] is None:
        if request_folder is not None:
            identity = sha256(request_folder.relative_to(campaign_output).as_posix().encode('utf-8')).hexdigest()[:20]
            for index, attempt in enumerate(stage['runtime_attempts'], start=1):
                runtime = campaign_output/'cli_runtime'/identity/f'attempt_{index}'
                _failure_artifacts(request_folder, runtime, f'attempt_{index}.json', f'attempt_{index}.log', attempt, files)
        return
    run = Path(stage['run'])
    if str((run/'source.zip').resolve()) in files:
        return
    for name in ('manifest.json', 'planning_manifest.json', 'planning_result.json', 'architecture_sentinel.json',
                 'submitted_problem.json', 'problem.json', 'initial_state.npz', 'source.zip'):
        _record_asset(files, run/name)
    planning = read_json(run/'planning_manifest.json')
    for row in read_json(run/'planning_result.json')['records']:
        folder = run/f"candidate_{row['index']:03d}"
        _record_asset(files, folder/'candidate.json')
        if read_json(folder/'candidate.json') != row:
            raise ValueError(f'Candidate record differs from planning outcome: {folder}')
        if row['sampled']:
            _record_asset(files, folder/'candidate.npz')
            with np.load(folder/'candidate.npz', allow_pickle=False) as arrays:
                candidate = Candidate(arrays['control'], float(arrays['duration']), int(arrays['seed']))
            if candidate.identity != row['identity']:
                raise ValueError(f'Saved candidate differs from planning identity: {folder}')
        if row['validated']:
            _record_asset(files, folder/'validation.json')
            if read_json(folder/'validation.json') != row['validation']:
                raise ValueError(f'Saved validation differs from planning record: {folder}')
        if 'initial_hash' in row:
            _record_asset(files, folder/'initial_free.npy')
            initial = np.load(folder/'initial_free.npy', allow_pickle=False)
            if sha256(initial.tobytes()).hexdigest() != row['initial_hash']:
                raise ValueError(f'Saved initializer differs from planning record: {folder}')
        if row['sampled'] and planning.get('detailed_diagnostics') and row.get('network_consumed_each_ddim_output'):
            for name in ('denoising.json', 'denoising.npz', 'observed_network_inputs.npy', 'initial_noise.npy'):
                _record_asset(files, folder/name)
            observed = np.load(folder/'observed_network_inputs.npy', allow_pickle=False)
            with np.load(folder/'denoising.npz', allow_pickle=False) as trace:
                if (len(observed) != row['observed_network_calls']
                        or not np.array_equal(observed[:, 0], trace['input'])
                        or not np.array_equal(observed[1:, 0], trace['output'][:-1])):
                    raise ValueError(f'Recorded network inputs disagree with the in-step diffusion output: {folder}')
        for name in ('optimization_result.json', 'optimization.json', 'failure.txt'):
            if (folder/name).is_file():
                _record_asset(files, folder/name)


def _main_inference_artifacts(smoke, protocol, files):
    protocol_hash = _record_asset(files, protocol)
    protocol_data = read_json(protocol)
    for path, expected in protocol_data['inputs'].items():
        _record_asset(files, path, expected)
    reference = smoke['recovery_receipt']
    current = reference['path']
    _record_asset(files, current, reference['sha256'])
    result = read_json(current)
    if (not 0 <= result['revision'] <= protocol_data['max_process_retries']
            or result['status'] != 'FINITE_PUBLIC_CANDIDATE' or result['stage'] != smoke['stage']
            or result['candidate']['sha256'] != smoke['candidate_sha256']):
        raise ValueError(f'Main inference result disagrees with its recovery receipt: {reference["path"]}')
    _record_asset(files, result['candidate']['path'], result['candidate']['sha256'])
    for revision in range(result['revision'], -1, -1):
        if result['revision'] != revision or result['protocol_sha256'] != protocol_hash:
            raise ValueError(f'Main inference recovery chain disagrees with its protocol: {current}')
        _planning_artifacts(result['stage'], files)
        previous = result['previous']
        if (previous is None) != (revision == 0):
            raise ValueError(f'Main inference recovery chain is discontinuous: {current}')
        if previous is not None:
            current = previous['path']
            _record_asset(files, current, previous['sha256'])
            result = read_json(current)
            if result['status'] != 'RESOURCE_BLOCK_BEFORE_CANDIDATE':
                raise ValueError(f'Main inference retried a non-resource result: {current}')


def _execution_artifacts(result, files, *, request_folder=None, campaign_output=None, require_replay_digest=False):
    execution_failure = result.get('execution_process_failure')
    replay_failure = result.get('replay_process_failure')
    legacy_failure = result.get('process_failure')
    if legacy_failure is not None:
        if result.get('execution_run'):
            replay_failure = legacy_failure
        else:
            execution_failure = legacy_failure
    if request_folder is not None:
        identity = sha256(request_folder.relative_to(campaign_output).as_posix().encode('utf-8')).hexdigest()[:20]
        for phase, log, failure in (('execution', 'native_execution.log', execution_failure),
                                    ('replay', 'independent_replay.log', replay_failure)):
            if failure is not None:
                _failure_artifacts(request_folder, campaign_output/'cli_runtime'/identity/phase,
                                   f'{phase}_receipt.json', log, failure, files)
            elif result.get(f'{phase}_resource_error') is not None:
                _record_asset(files, request_folder/f'{phase}_receipt.json')
                _record_asset(files, request_folder/log)
        if (request_folder/'closed_loop.json').is_file():
            _record_asset(files, request_folder/'closed_loop.json')
            if read_json(request_folder/'closed_loop.json') != result:
                raise ValueError(f'Closed-loop outcome differs from its original receipt: {request_folder}')
    if not result.get('execution_run'):
        return
    run = Path(result['execution_run'])
    for name in ('manifest.json', 'source.zip'):
        _record_asset(files, run/name)
    incomplete_execution = execution_failure is not None or result.get('execution_resource_error') is not None
    for name in ('result.json', 'validation_before_execution.json'):
        if not incomplete_execution or (run/name).is_file():
            _record_asset(files, run/name)
    if result.get('execution_resource_error') is not None:
        _record_asset(files, run/'error.txt')
    trace = result.get('recorded_trace')
    if trace is None:
        trace = next((name for name in ('execution.npz', 'execution_partial.npz') if (run/name).is_file()), None)
    trace_digest = None
    if trace is not None:
        trace_digest = _record_asset(files, run/trace, result.get('execution_sha256'))
        _record_asset(files, run/'provenance.json')
        for name in ('execution.json', 'acceptance.json'):
            if not incomplete_execution or (run/name).is_file():
                _record_asset(files, run/name)
        provenance = read_json(run/'provenance.json')
        _planning_artifacts(dict(run=provenance['planning_directory']), files)
    if result.get('replay_run'):
        replay = Path(result['replay_run'])
        for name in ('manifest.json', 'source.zip'):
            _record_asset(files, replay/name)
        if result.get('replay_resource_error') is not None:
            _record_asset(files, replay/'error.txt')
            return
        _record_asset(files, replay/'result.json')
        report = read_json(replay/'result.json')
        if (report != result['replay_report'] or Path(report['source']).resolve() != run.resolve()
                or report['source_file'] != trace):
            raise ValueError(f'Replay source differs from the recorded execution trace: {replay}')
        if require_replay_digest or 'source_sha256' in report:
            if trace_digest is None or report.get('source_sha256') != trace_digest:
                raise ValueError(f'Replay source digest differs from the recorded execution trace: {replay}')


def _application_reports(output, name, record=None):
    """Return atomic terminal reports in numeric order, preserving the legacy root."""
    output=Path(output)
    application=output/'executions/applications'/name
    if record is None and (output/'campaign_state.json').is_file():
        task=next(task for task,label in APPLICATION_TASKS if label==name)
        record=read_json(output/'campaign_state.json')['work_units'].get(task)
    versions=[(0,application/'result.json')]
    retries=application/'retries'
    if retries.is_dir():
        for folder in retries.iterdir():
            suffix=folder.name.removeprefix('retry_')
            if folder.is_dir() and suffix.isdigit() and int(suffix)>0 and folder.name==f'retry_{int(suffix):03d}':
                versions.append((int(suffix),folder/'result.json'))
    reports=[]
    for number,path in sorted(versions):
        if not path.is_file():
            continue
        result=read_json(path)
        if number or 'application_retry' in result:
            protocol=result.get('application_protocol',{})
            protocol_path=application/'protocol.json'
            if (result.get('application_retry')!=number or result.get('application')!=name
                    or Path(protocol.get('path','')).resolve()!=protocol_path.resolve()):
                raise ValueError(f'Application result differs from its version or shared protocol: {path}')
            check_digest(protocol_path,protocol['sha256'])
            previous=result.get('previous_result')
            if number:
                if not reports or not isinstance(previous,dict):
                    raise ValueError(f'Application retry lacks its previous terminal result: {path}')
                prior=reports[-1]
                if Path(previous.get('path','')).resolve()!=prior.resolve():
                    raise ValueError(f'Application retry changed its previous result: {path}')
                check_digest(prior,previous['sha256'])
                requests=[] if record is None else record.get('application_retry_requests',[])
                requested=[row for row in requests if row.get('number')==number and row.get('explicit') is True]
                if len(requested)!=1 or record.get('application_retry',0)<number:
                    raise ValueError(f'Application retry has no explicit registered request: {path}')
                source=requested[0].get('source_receipt',{})
                if (Path(source.get('path','')).resolve()!=prior.resolve() or source.get('sha256')!=previous['sha256']):
                    raise ValueError(f'Application retry source differs from its registered receipt: {path}')
            elif previous is not None:
                raise ValueError(f'Initial application result unexpectedly refers to another version: {path}')
        if record is not None:
            for asset in record.get('outputs',[]):
                if Path(asset['path']).resolve()==path.resolve():
                    check_digest(path,asset['sha256'])
        reports.append(path)
    return reports


def _application_artifacts(output, name, files, record=None):
    """Index every committed application version, including a publishing RUNNING retry."""
    reports=_application_reports(output,name,record)
    for report in reports:
        application=report.parent
        _record_asset(files,report)
        result=read_json(report)
        for field in ('application_protocol','previous_result'):
            reference=result.get(field)
            if reference is not None:
                _record_asset(files,reference['path'],reference['sha256'])
        _record_asset(files,result['public_problem'],result['problem_sha256'])
        _planning_artifacts(result['planning'],files,request_folder=application/'planning',campaign_output=output)
        _execution_artifacts(result['native_outcomes'],files,request_folder=application/'closed_loop',campaign_output=output)
        evidence=result.get('trajectory_evidence',{})
        for path,expected in evidence.get('source_artifacts_sha256',{}).items():
            _record_asset(files,path,expected)
        for collection in ('complete','incomplete'):
            for row in evidence.get(collection,[]):
                _record_asset(files,row['path'],row['sha256'])
    return reports


def _loader_resume_artifacts(report_file, files):
    """Bind the two committed T26 probe shards and their original exit evidence."""
    _record_asset(files, report_file)
    report = read_json(report_file)
    folder = Path(report['restored_fixture'])
    _record_asset(files, folder/'inputs.json')
    checkpoint_file = folder/'interruption_checkpoint.json'
    _record_asset(files, checkpoint_file, report['interruption_checkpoint_sha256'])
    checkpoint = read_json(checkpoint_file)
    if (checkpoint['requested_exit'] != 91
            or checkpoint['shard_sha256'] != report['unchanged_shard_sha256']
            or checkpoint['shard_mtime_ns'] != report['unchanged_shard_mtime_ns']):
        raise ValueError('Loader resume checkpoint differs from its committed audit')
    for index in (0, 1):
        chunk_file = folder/f'chunk_{index:03d}.json'
        _record_asset(files, chunk_file)
        chunk = read_json(chunk_file)
        if chunk['path'] != f'chunk_{index:03d}.npz':
            raise ValueError('Loader resume shard differs from its registered filename')
        shard = folder/chunk['path']
        _record_asset(files, shard, chunk['dataset_sha256'])
        if index == 0:
            _record_asset(files, shard, report['unchanged_shard_sha256'])
    resumed_file = folder/'resumed_process.json'
    _record_asset(files, resumed_file)
    if read_json(resumed_file)['exit_code'] != report['resumed_exit'] or report['resumed_exit'] != 0:
        raise ValueError('Loader resumed process differs from its committed exit')
    initial_file = folder/'interrupted_process.json'
    observed = report['interrupted_exit_observed']
    if observed != (report['interrupted_exit'] is not None):
        raise ValueError('Loader interrupted process observation is inconsistent')
    if observed or initial_file.is_file():
        _record_asset(files, initial_file)
        if (read_json(initial_file)['exit_code'] != report['interrupted_exit']
                or report['interrupted_exit'] not in (None, 91)):
            raise ValueError('Loader interrupted process differs from its committed exit')


def _indirect_artifacts(work, records):
    files = {}
    output = work.output
    completed = {task for task, record in records.items() if record['status'] == 'DONE'}
    if 'T24' in completed:
        _dataset_artifacts(output/'datasets/manifest.json', files)
    if 'T25' in completed:
        for row in read_json(output/'datasets/native_audit.json')['records']:
            _record_asset(files, row['path'], row['sha256'])
    if 'T26' in completed:
        _loader_resume_artifacts(output/'datasets/loader_test.json', files)
    if 'T30' in completed:
        representation = read_json(output/'checkpoints/representation_audit.json')
        _record_asset(files, representation['public_problem'], representation['public_sha256'])
        for path, expected in representation['inputs'].items():
            _record_asset(files, path, expected)
    if 'T31' in completed:
        contract = read_json(output/'checkpoints/model_contract.json')
        subset = Path(contract['variants']['M1']['dataset'])/'dataset_manifest.json'
        _dataset_artifacts(subset, files)
    if 'T32' in completed:
        models = read_json(output/'checkpoints/ablation_manifest.json')['models']
        _record_asset(files, models['M0']['checkpoint'], models['M0']['checkpoint_hash'])
        for name in ('M1', 'M2', 'M3'):
            _training_artifacts(output/'checkpoints'/name/'receipt.json', files)
    if 'T34' in completed:
        _training_artifacts(output/'checkpoints/main/receipt.json', files)
        smoke = read_json(output/'checkpoints/main_manifest.json')['inference_smoke']
        if 'recovery_receipt' not in smoke:
            receipts = [row for row in records['T34']['outputs'] if Path(row['path']).name == 'inference_receipt.json']
            if len(receipts) != 1:
                raise ValueError('T34 has no committed main inference recovery receipt')
            smoke = dict(smoke, recovery_receipt=receipts[0])
        _main_inference_artifacts(smoke, output/'checkpoints/main_inference/protocol.json', files)
    if 'T13' in completed:
        for case in read_json(output/'diagnostics/hint16/comparison.json')['cases']:
            for hint in case['arms'].values():
                for stage in hint.values():
                    _planning_artifacts(stage, files)
    if 'T33' in completed:
        for case in read_json(output/'ablations/conditions/comparison.json')['all_results']:
            for model in case['arms'].values():
                for stage in model.values():
                    _planning_artifacts(stage, files)
    for task, relative, case_field, arm_field, requests in (
        ('T42', 'ablations/guidance/comparison.json', 'cases', 'stages', 'ablations/guidance/tasks'),
        ('T43', 'ablations/baseline_audit.json', 'tasks', 'comparisons', 'ablations/baselines'),
        ('T51', 'benchmarks/test96/comparison.json', 'cases', 'arms', 'benchmarks/test96/tasks'),
    ):
        if task in completed:
            for case in read_json(output/relative)[case_field]:
                case_id = case['task'] if task == 'T43' else case['id']
                for name, stage in case[arm_field].items():
                    reused = task == 'T43' and name in ('B3', 'B4', 'B5')
                    folder = None if reused else output/requests/case_id/name
                    _planning_artifacts(stage, files, request_folder=folder, campaign_output=output)
    if 'T50' in completed:
        frozen = output/'benchmarks/test96/frozen'
        manifest = read_json(frozen/'manifest.json')
        witnesses = {row['task']: row for row in manifest['witness_index']}
        if len(witnesses) != len(manifest['witness_index']) or set(witnesses) != {row['id'] for row in manifest['problems']}:
            raise ValueError('Frozen Test96 witness index does not match the public task roster')
        for row in manifest['problems']:
            public = frozen/row['path']
            _record_asset(files, public, row['sha256'])
            _record_asset(files, public.parent/'initial_state.npz', row['initial_state_sha256'])
            offline = public.parent.parent/'offline'
            witness = witnesses[row['id']]
            _record_asset(files, offline/'anchor.json', witness['private_identity_sha256'])
            _record_asset(files, offline/'anchor.npz', witness['anchor_sha256'])
            for admission in row['admissions']:
                _record_asset(files, frozen/admission['ledger'])
    if 'T54' in completed:
        for updates, cases in read_json(output/'benchmarks/budget/comparison.json')['cases_by_update_cap'].items():
            for case in cases:
                for name, stage in case['arms'].items():
                    root = (output/'benchmarks/test96/tasks' if updates == '12' or name == 'B3'
                            else output/'benchmarks/budget'/f'updates_{updates}')
                    _planning_artifacts(stage, files, request_folder=root/case['id']/name, campaign_output=output)
    if 'T60' in completed:
        for attempt in read_json(output/'executions/test96/manifest.json')['attempts']:
            folder = output/'executions/test96'/attempt['id']/attempt['method']
            _record_asset(files, folder/'execution_attempt.json')
            if read_json(folder/'execution_attempt.json') != attempt:
                raise ValueError(f'Native attempt differs from the execution manifest: {folder}')
            _execution_artifacts(attempt['result'], files, request_folder=folder, campaign_output=output,
                                 require_replay_digest=True)
    for task, name in APPLICATION_TASKS:
        blocked = records.get(task, {}).get('status') == 'BLOCKED'
        if task in completed or blocked:
            reports=_application_artifacts(output,name,files,record=records[task])
            if task in completed and not reports:
                raise ValueError(f'Completed application lacks a terminal report: {name}')
    if 'T72' in completed:
        result = read_json(output/'reports/reproduction.json')
        _record_asset(files, result['original_candidate'], result['original_sha256'])
        _record_asset(files, result['regenerated_candidate'], result['regenerated_sha256'])
        if result.get('regenerated_planning_run'):
            _planning_artifacts(dict(run=result['regenerated_planning_run']), files)
        if result.get('scope') == 'FORMAL_NEGATIVE_RESULT':
            receipt, evidence = _formal_no_b5_evidence(output)
            _record_asset(files, receipt, result['no_b5_evidence_sha256'])
            for field in ('comparison', 'audit', 'development_receipt'):
                _record_asset(files, evidence[field+'_path'], evidence[field+'_sha256'])
        _execution_artifacts(result['replay'], files,
                             request_folder=output/'reports/reproduction_run/execution', campaign_output=output,
                             require_replay_digest=True)
    return files


def _reproduction_case(cases, executions):
    complete = {
        (row['id'], row['planning_run'], row['selected'])
        for row in executions
        if row['method'] == 'B5' and row['result']['execution_status'] == 'EXECUTION_VALID'
        and row['result']['replay_status'] == 'REPLAY_VALID'
    }
    accepted = [case for case in cases if case['arms']['B5']['selection'] is not None]
    preferred = [case for case in accepted if (case['id'], case['arms']['B5']['run'],
                                              case['arms']['B5']['selection']) in complete]
    return next(iter(preferred or accepted), None)


def _formal_no_b5_evidence(output):
    receipt = output/'ablations/e2e_smoke/formal_no_b5_strict_pass.json'
    evidence = read_json(receipt)
    if (evidence['scope'] != 'FROZEN_TEST96_SCIENTIFIC_NEGATIVE_RESULT'
            or evidence['T46_status'] != 'BLOCKED' or evidence['core_PLAN_VALID_established'] is not False
            or evidence['requested_candidates'] != 1728 or evidence['methods']['B5']['candidate_passes'] != 0):
        raise ValueError(f'Invalid formal no-B5 evidence: {receipt}')
    freeze = output/'ablations/freeze_manifest.json'
    check_digest(freeze, evidence['freeze_sha256'])
    sources = {
        'comparison': output/'benchmarks/test96/comparison.json',
        'audit': output/'benchmarks/test96/audit.json',
        'development_receipt': receipt.with_name('development_no_strict_pass.json'),
    }
    for field, path in sources.items():
        if Path(evidence[field+'_path']).resolve() != path.resolve():
            raise ValueError(f'Formal no-B5 evidence refers to a different {field}: {receipt}')
        check_digest(path, evidence[field+'_sha256'])
    return receipt, evidence


def _formal_b5_observation_limit(output):
    directory = output/'ablations/e2e_smoke'
    receipt = directory/'formal_b5_observation_insufficient.json'
    if not receipt.is_file():
        return None
    evidence = read_json(receipt)
    if ((directory/'formal_no_b5_strict_pass.json').is_file()
            or evidence['schema'] != 'ffgd_formal_b5_observation_insufficient_v1'
            or evidence['scope'] != 'FROZEN_TEST96_INSUFFICIENT_PHYSICAL_EVIDENCE'
            or evidence['requested_candidates'] != 1728):
        raise ValueError(f'Conflicting or incomplete B5 observation evidence: {receipt}')
    check_digest(output/'ablations/freeze_manifest.json', evidence['freeze_sha256'])
    for field in ('comparison', 'audit'):
        path = output/'benchmarks/test96'/f'{field}.json'
        if Path(evidence[field+'_path']).resolve() != path.resolve():
            raise ValueError(f'B5 observation evidence refers to a different {field}: {receipt}')
        check_digest(path, evidence[field+'_sha256'])
    return receipt


def _reproduction_candidate_receipt(stage, row):
    index = row['candidate_index']
    folder = Path(stage['run'])/f'candidate_{index:03d}'
    original = read_json(folder/'candidate.json')
    if (original['index'] != index or original['seed'] != row['seed'] or original['status'] != row['status']
            or not original['sampled'] or not original['validated']):
        raise ValueError(f'Candidate summary differs from original reproduction evidence: {folder}')
    verdict = read_json(folder/'validation.json')
    if verdict != original['validation'] or verdict['status'] != row['status'] or not verdict['input_unchanged']:
        raise ValueError(f'Candidate does not have a matching read-only verdict: {folder}')
    return original


def _first_reproducible_rejection(cases):
    for case in cases:
        stage = case['arms']['B5']
        if stage['run'] is not None:
            for record in stage['records']:
                if record['status'] == 'REJECTED':
                    candidate = _reproduction_candidate_receipt(stage, record)
                    return case, candidate['index']
    return None, None


def _representative_figures(output, cases, attempts):
    """Choose from observed traces in frozen order and retain the original inputs."""
    from ffgd_v2_render import check_recorded_render, render_saved_execution
    from ffgd_v2_test96 import METHOD_IDENTITIES

    target = output/'figures/example'
    for trace in ('execution.npz', 'execution_partial.npz'):
        available = [row for row in attempts if row['result'].get('recorded_trace') == trace
                     and (row['result'].get('execution_steps') or 0) > 0]
        if not available:
            continue
        selected = next((row for row in available if row['method'] == 'B5'), available[0])
        result = selected['result']
        source = Path(result['execution_run'])
        check_digest(source/trace, result['execution_sha256'])
        provenance = source/'provenance.json'
        problem = Path(read_json(provenance)['planning_directory'])/'problem.json'
        inputs = [source/trace, provenance, problem]
        snapshot = read_json(problem)['initial'].get('snapshot_file')
        if snapshot is not None:
            inputs.append(problem.parent/snapshot)
        figures = render_saved_execution(source, target, recorded_trace=trace)
        check_recorded_render(figures,result)
        return figures, dict(task=selected['id'], method=selected['method'], source_execution=str(source),
                             trace=trace, execution_status=result['execution_status'], replay_status=result['replay_status'],
                             source_artifacts_sha256={str(path):digest(path) for path in inputs})

    for method in ('B5', *[key for key in METHOD_IDENTITIES if key != 'B5']):
        for case in cases:
            stage = case['arms'][method]
            if stage['run'] is None:
                continue
            run = Path(stage['run'])
            index = stage['selection']
            if index is None:
                file = next(iter(sorted(run.glob('candidate_*/candidate.npz'))), None)
                if file is None:
                    continue
            else:
                file = run/f'candidate_{index:03d}'/'candidate.npz'
            raw = file.with_name('candidate.json')
            problem = output/'benchmarks/test96/frozen'/case['path']
            check_digest(problem, case['sha256'])
            figures = _plot_saved_candidate(stage, problem, target, candidate_file=file)
            return figures, dict(task=case['id'], method=method, source_candidate=str(file),
                                 candidate_status=read_json(raw)['status'], trace=None,
                                 source_artifacts_sha256={str(path):digest(path) for path in (file, raw, problem)})
    return [], None


def make_figures(work):
    from ffgd_v2_paper import _make_figures
    from ffgd_v2_plot_hint16 import render_hint16
    from ffgd_v2_plot_primary_results import render_controlled_budget_results, render_primary_results

    analysis_file,comparison_file,budget_file,execution_file=_report_paths(work)
    output=work.output/'figures'
    hint_pdf, hint_receipt = render_hint16(work.output/'diagnostics/hint16', output)
    inputs=(analysis_file,comparison_file,budget_file,execution_file,hint_receipt)
    input_hashes={str(file):digest(file) for file in inputs}
    report=work.output/'reports/figure_audit.json'
    summary='从真实记录生成 Hint16 终点诊断及 Test96 通过率、配对区间、预算、失败门和运动质量图'
    if report.is_file():
        saved=read_json(report)
        if saved['inputs_sha256'] != input_hashes:
            raise ValueError(f'Figure inputs differ from the committed audit: {report}')
        for file, expected in (saved.get('representative') or {}).get('source_artifacts_sha256', {}).items():
            check_digest(file, expected)
        for file, expected in saved['figure_sha256'].items():
            check_digest(file, expected)
        return done([report, *map(Path, saved['figure_sha256']), hint_receipt], summary)
    from matplotlib import get_backend

    analysis,comparison,by_budget,executions=[read_json(path) for path in (analysis_file,comparison_file,budget_file,execution_file)]
    check_digest(comparison_file,analysis['comparison_sha256'])
    if sum(row['candidates'] for row in analysis['methods'].values())!=1728 or len(comparison['cases'])!=96:
        raise ValueError('Figure source does not have the frozen Test96 denominator')
    figures=[hint_pdf, *_make_figures(output,analysis,comparison),
             render_primary_results(output/'registered_planning.pdf',analysis),
             render_controlled_budget_results(output/'controlled_budget_subsets.pdf',by_budget)]

    representative_figures, representative = _representative_figures(work.output, comparison['cases'], executions['attempts'])
    figures.extend(representative_figures)
    for file in figures:
        if file.stat().st_size==0:
            raise ValueError(f'Empty figure output: {file}')
        if file.suffix=='.pdf':
            with file.open('rb') as stream:
                if stream.read(4)!=b'%PDF':
                    raise ValueError(f'Invalid vector figure: {file}')
    _write_frozen(report,dict(figure_sha256={str(file):digest(file) for file in figures},
                              inputs_sha256=input_hashes,
                              primary_tasks=96,primary_requested_candidates=1728,multi_budget_tasks=16,
                              multi_budget_failure_time_cap_seconds=by_budget['failed_requests_time_limit_seconds'],
                              plotting_environment=dict(matplotlib=version('matplotlib'),numpy=np.__version__,
                                                        backend=get_backend()),representative=representative))
    return done([report,*figures,hint_receipt], summary)


def _paired_terminal_correction(cases, tolerances):
    position_limit=1000*tolerances['position_m']
    rotation_limit=float(np.degrees(tolerances['rotation_rad']))
    native_verdicts={'PLAN_VALID','REJECTED'}
    requested=entered=entered_and_valid=0
    delta_position,delta_rotation=[],[]
    remaining_gates=Counter()
    for task in cases:
        for bare,guided in zip(task['arms']['B3']['records'],task['arms']['B5']['records'],strict=True):
            requested+=1
            if (bare['candidate_index'],bare['seed'])!=(guided['candidate_index'],guided['seed']):
                raise ValueError(f'Paired terminal diagnostic has unequal candidate identities for {task["id"]}')
            if any(row['status'] not in native_verdicts or not row.get('initial_noise_hash') or not row.get('noise_levels')
                   for row in (bare,guided)):
                continue
            if bare['initial_noise_hash']!=guided['initial_noise_hash'] or bare['noise_levels']!=guided['noise_levels']:
                raise ValueError(f'Paired terminal diagnostic has unequal noise or DDIM schedules for {task["id"]}')
            p0,p1=(row.get('terminal_position_mm') for row in (bare,guided))
            r0,r1=(row.get('terminal_rotation_deg') for row in (bare,guided))
            if any(value is None or not np.isfinite(value) for value in (p0,p1,r0,r1)):
                continue
            delta_position.append(p1-p0)
            delta_rotation.append(r1-r0)
            if (p0>position_limit or r0>rotation_limit) and p1<=position_limit and r1<=rotation_limit:
                entered+=1
                entered_and_valid+=guided['status']=='PLAN_VALID'
                if guided['status']=='REJECTED':
                    remaining_gates.update(guided['failures'])
    return dict(requested_pairs=requested,measured_pairs=len(delta_position),unmeasured_pairs=requested-len(delta_position),
                position_limit_mm=position_limit,rotation_limit_deg=rotation_limit,entered_strict_pose=entered,
                entered_and_passed=entered_and_valid,rejection_gates_after_pose_alignment=dict(remaining_gates),
                median_position_change_mm=median(delta_position) if delta_position else None,
                median_rotation_change_deg=median(delta_rotation) if delta_rotation else None)


def _bare_terminal_diagnostic(cases, seeds, coverage, reference_directory):
    from ffgd_v2_test96 import _terminal_coverage

    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError('The terminal diagnostic requires distinct registered seeds')
    rows_by_seed = {seed: [] for seed in seeds}
    limits = dict(near_position_mm=coverage['position_envelope_mm'], near_rotation_deg=coverage['orientation_envelope_deg'])
    reference_files, reference_poses = [], []
    for case in cases:
        rows = case['arms']['B3']['records']
        if [(row['candidate_index'], row['seed']) for row in rows] != list(enumerate(seeds)):
            raise ValueError(f'Unguided terminal diagnostic differs from the registered seeds for {case["id"]}')
        for row in rows:
            rows_by_seed[row['seed']].append(row)

        reference = reference_directory/f'{case["id"]}.json'
        check_digest(reference, case['reference_sha256'])
        receipt = read_json(reference)
        if (receipt['public_problem_sha256'], receipt['public_initial_sha256']) != (case['sha256'], case['initial_state_sha256']):
            raise ValueError(f'Terminal estimate belongs to a different public task: {reference}')
        reference_files.append(reference)
        estimate = receipt['PRIMARY']['estimate']
        if estimate is None:
            reference_poses.append(dict(status='NO_ESTIMATE', terminal_position_mm=None, terminal_rotation_deg=None))
            continue
        tips = estimate['chosen']['tips']
        if sorted(row['tip'] for row in tips) != [0, 1]:
            raise ValueError(f'Terminal estimate is missing a tip: {reference}')
        errors = [(row['position_error_m'], row['rotation_error_rad']) for row in tips]
        if any(not np.isfinite(pair).all() or min(pair) < 0 for pair in errors):
            raise ValueError(f'Invalid estimated terminal error: {reference}')
        reference_poses.append(dict(status='ESTIMATED', terminal_position_mm=1000*max(row[0] for row in errors),
                                    terminal_rotation_deg=float(np.degrees(max(row[1] for row in errors)))))

    by_seed = []
    for seed, rows in rows_by_seed.items():
        result = _terminal_coverage(rows, limits)
        measured = [(row['terminal_position_mm'], row['terminal_rotation_deg']) for row in rows
                    if row['terminal_position_mm'] is not None and row['terminal_rotation_deg'] is not None]
        if any(not np.isfinite(pair).all() or min(pair) < 0 for pair in measured):
            raise ValueError(f'Invalid measured terminal error for seed {seed}')
        by_seed.append(dict(seed=seed, requests=result['candidates'], measured_poses=len(measured), near=result['near'],
                            median_position_mm=median(row[0] for row in measured) if measured else None,
                            median_rotation_deg=median(row[1] for row in measured) if measured else None))
    totals = (sum(row['requests'] for row in by_seed), sum(row['near'] for row in by_seed),
              sum(row['measured_poses'] for row in by_seed))
    if totals != (coverage['candidates'], coverage['near'], coverage['candidates']-coverage['outcomes'].get('unmeasured_pose',0)):
        raise ValueError('Unguided seed breakdown differs from the audited terminal totals')
    public = _terminal_coverage(reference_poses, limits)
    return dict(public_estimate=dict(evaluator='COARSE_FLOATING_BASE_REFERENCE', tasks=public['candidates'],
                                     measured=public['candidates']-public['outcomes'].get('unmeasured_pose',0), near=public['near']),
                unguided_evaluator='INDEPENDENT_NATIVE_VALIDATION', by_seed=by_seed), reference_files


def _training_corpus_evidence(data, quality, native, model):
    kept = {label: data[label.lower()]['families'] for label in ('TRAIN','VAL')}
    samples = {label: data[label.lower()]['samples'] for label in kept}
    modes = {int(size):count for size,count in quality['modes_per_family'].items()}
    levels = quality['validation_levels']
    audited = Counter(row['status'] for row in native['records'])
    if (quality['split_certified'] != kept or quality['split_requested'] != quality['split_completed']
            or sum(modes.values()) != sum(quality['split_completed'].values())
            or sum(size*count for size,count in modes.items()) != data['accepted']
            or sum(samples.values()) != data['accepted'] or sum(levels.values()) != data['accepted']
            or native['eligible'] != levels.get('SCREEN_VALID',0) or audited != native['outcomes']
            or sum(audited.values()) != native['sample_size'] or quality['normalization_fit_split'] != 'TRAIN'
            or quality['normalization_fit_rows'] != samples['TRAIN'] or model['train'] != samples['TRAIN']
            or model['val'] != samples['VAL'] or model['dataset_hash'] != data['data_hash']):
        raise ValueError('The training corpus, native audit, or trained checkpoint has a different denominator')
    return dict(processed_family_slots=quality['split_completed'],retained_families=kept,retained_trajectories=samples,
                modes_per_family={str(size):count for size,count in modes.items()},
                retained_difficult_families=quality['retained_difficult'],validation_levels=levels,
                measured_within_family_pairs=quality['measured_pairwise_modes'],
                median_pairwise_path_difference={key:quality['diversity'][key]['median']
                                                 for key in ('joint_path_max_rad','tip_path_max_m','base_path_max_rotation_rad')},
                native_audit=dict(eligible=native['eligible'],checked=native['sample_size'],outcomes=native['outcomes']),
                normalization_fit_rows=quality['normalization_fit_rows'],updates=model['updates'])


def _physical_calibration_evidence(report):
    rows = report['records']
    keys = ('qpos_difference','qvel_difference','max_actuator_difference_nm','linear_momentum','angular_momentum')
    if (not rows or any(row['drive_channels'] != 67 or not row['passed'] for row in rows)
            or any(not np.isfinite(row[key]) or row[key]<0 for row in rows for key in keys)):
        raise ValueError('The published same-formula calibration lacks passing numerical measurements')
    return dict(durations_seconds=[row['duration_seconds'] for row in rows],drive_channels=67,
                comparison=report['comparison'],maxima={key:max(row[key] for row in rows) for key in keys},
                absolute_tolerances=report['absolute_tolerances'])


def _native_execution_quality(attempts, methods):
    """Summarize measured full native horizons and retain their source identities."""
    selected = Counter(row['method'] for row in attempts if row['selected'] is not None)
    recorded_full = Counter()
    measurements = {name: {} for name in methods}
    missing = {name: {} for name in methods}
    source_hashes = {}
    for attempt in attempts:
        result = attempt['result']
        if attempt['selected'] is None or result.get('recorded_trace') != 'execution.npz':
            continue
        steps = result['execution_steps']
        if steps <= 0 or steps != result['planned_steps']:
            continue
        task, method = attempt['id'], attempt['method']
        recorded_full[method] += 1
        if result.get('native_status') != 'FINISHED' or result['execution_status'] == 'INCOMPLETE_BUDGET':
            missing[method][task] = 'FULL_TRACE_WITHOUT_EXECUTION_ACCEPTANCE'
            continue
        source = Path(result['execution_run'])/'result.json'
        native = read_json(source)
        summary, acceptance = native['execution'], native['acceptance']
        errors = result['execution_task_errors']
        if (summary['status'] != 'FINISHED'
                or (summary['actual_steps'],summary['planned_steps']) != (steps,steps)
                or summary['candidate_hash'] != result['selected_candidate_hash']
                or acceptance['status'] != result['execution_status'] or acceptance['task_errors'] != errors
                or acceptance['gates'] != result['execution_gates']
                or len(errors) != 2 or {tip['tip'] for tip in errors} != {0,1}):
            raise ValueError(f'Full native measurements differ from the selected execution receipt: {source}')
        source_hashes[str(source)] = digest(source)
        if any('position_m' not in tip or 'rotation_rad' not in tip for tip in errors):
            missing[method][task] = 'TERMINAL_POSE_UNMEASURED'
            continue
        metrics = dict(
            terminal_position_mm=1000*max(tip['position_m'] for tip in errors),
            terminal_rotation_deg=float(np.degrees(max(tip['rotation_rad'] for tip in errors))),
            q67_peak_tracking_deg=float(np.degrees(summary['max_joint_tracking'])),
            minimum_clearance_mm=1000*summary['min_clearance'],
            peak_raw_torque_percent=100*summary['raw_torque_ratio'],
            peak_linear_momentum_residual_kg_m_s=summary['linear_momentum_residual'],
            peak_angular_momentum_residual_kg_m2_s=summary['angular_momentum_residual'],
            base_max_translation_mm=1000*summary['maximum_base_translation_m'],
            base_max_rotation_deg=float(np.degrees(summary['maximum_base_rotation_rad'])))
        if not all(np.isfinite(value) for value in metrics.values()):
            missing[method][task] = 'NONFINITE_MEASUREMENT'
            continue
        if task in measurements[method]:
            raise ValueError(f'Duplicate native measurement for {task}, {method}')
        measurements[method][task] = dict(metrics=metrics,source=str(source),
                                           execution_status=result['execution_status'],
                                           replay_status=result['replay_status'])

    by_method = {}
    for name, rows in measurements.items():
        columns = ({key: [row['metrics'][key] for row in rows.values()]
                    for key in next(iter(rows.values()))['metrics']} if rows else {})
        by_method[name] = dict(selected_requests=selected[name], full_horizons=len(rows),
                               full_recorded_horizons=recorded_full[name],
                               without_full_measurements=selected[name]-len(rows),
                               unmeasured_full_horizons=missing[name],
                               summaries={key:dict(minimum=min(values),median=median(values),maximum=max(values))
                                          for key,values in columns.items()}, by_task=rows)
    b2, b5 = measurements['B2'], measurements['B5']
    common = sorted(b2.keys() & b5.keys())
    deltas = {key:median(b5[task]['metrics'][key]-b2[task]['metrics'][key] for task in common)
              for key in b5[common[0]]['metrics']} if common else {}
    return dict(by_method=by_method, source_results_sha256=source_hashes,
                paired_b5_minus_b2=dict(common_tasks=common, median_paired_differences=deltas))


def render_manuscript(work):
    from ffgd_v2_plot_hint16 import HINT16_CAPTION

    def tex(value):
        return str(value).replace('_', r'\_')

    def status_label(value):
        return str(value).lower().replace('_',' ')

    def evidence(path, *fields):
        return dict(path=str(path), sha256=digest(path), fields=list(fields))

    def committed_source(task, source):
        unit=units[task]
        outputs={Path(row['path']).resolve():row['sha256'] for row in unit['outputs']}
        if unit['status']!='DONE' or source.resolve() not in outputs:
            raise ValueError(f'Manuscript requires the committed {task} evidence')
        check_digest(source,outputs[source.resolve()])

    def scientific(value):
        digits, exponent = f'{value:.2e}'.split('e')
        return rf'\({digits}\times10^{{{int(exponent)}}}\)'

    analysis_file,comparison_file,budget_file,execution_file=_report_paths(work)
    analysis=read_json(analysis_file)
    observation_coverage = analysis.get('observation_coverage', {})
    primary_labels = {'B4_minus_B2':'learned initialization', 'B5_minus_B4':'within-denoising timing'}
    contrast_coverage = observation_coverage.get('primary_contrasts', {})
    criterion_summary, contrast_status = {}, {}
    for key, label in primary_labels.items():
        met = analysis['primary_paired_contrasts'][key]['meets_joint_advantage_criterion']
        observed = contrast_coverage.get(key)
        complete = observed is not None and observed['evidence_scope'] == 'FULL_PAIRED_HARD_VERDICTS'
        contrast_status[key] = ('OBSERVATION_LIMITED' if not complete and (observed is not None or met)
                                else 'SUPPORTED' if met else 'UNMET')
        criterion_summary[key] = (f'The registered operational criterion for {label} was '
                                  f'{"met" if met else "unmet"}.')
        if observed is not None and not complete:
            criterion_summary[key] += (
                f' Independent hard verdicts were complete for {observed["full_physical_pair_tasks"]} of '
                f'{observed["task_pairs_requested"]} task pairs, which limits physical attribution.')
        elif observed is None and met:
            criterion_summary[key] += ' A complete independent-verdict denominator was unavailable.'
    executions=read_json(execution_file)
    audit_file=analysis_file.with_name('audit.json')
    t55_file=work.output/'reports/claim_matrix.json'
    t55=read_json(t55_file)
    check_digest(analysis_file, t55['test96_analysis_sha256'])
    check_digest(audit_file, t55['audit_sha256'])
    audit=read_json(audit_file)
    check_digest(comparison_file, analysis['comparison_sha256'])
    check_digest(comparison_file, audit['comparison_sha256'])
    check_digest(comparison_file, executions['comparison_sha256'])
    pose_coverage={name:row['approximate_pose'] for name,row in analysis['methods'].items()}
    bare_pose=pose_coverage['B3']
    bare_target=analysis['research_targets']['bare_approximate_pose_rate']
    for name,pose in pose_coverage.items():
        expected=analysis['methods'][name]['candidates']
        if (pose['candidates']!=expected or sum(pose['outcomes'].values())!=expected
                or pose['near']!=pose['outcomes'].get('near',0)
                or pose['position_envelope_mm']!=bare_pose['position_envelope_mm']
                or pose['orientation_envelope_deg']!=bare_pose['orientation_envelope_deg']):
            raise ValueError(f'Manuscript approximate-pose coverage differs from the registered denominator or envelope for {name}')
    if (bare_target['hits'],bare_target['count'])!=(bare_pose['near'],bare_pose['candidates']):
        raise ValueError('Manuscript bare-diffusion target uses a different outcome denominator')
    replay_file=execution_file.with_name('replay_report.json')
    replay=read_json(replay_file)
    check_digest(execution_file, replay['manifest_sha256'])
    hint_file=work.output/'diagnostics/hint16/analysis.json'
    hint=read_json(hint_file)
    hint_figure=work.output/'figures/ffgd_v2_hint16.pdf'
    hint_figure_receipt=hint_figure.with_suffix('.json')
    hint_figure_source=read_json(hint_figure_receipt)
    check_digest(hint_figure, hint_figure_source['figure_sha256'])
    hint_figure_relative=Path(os.path.relpath(hint_figure, work.root/'paper')).as_posix()
    hint_decision_file=work.output/'diagnostics/endpoint_decision.json'
    hint_decision=read_json(hint_decision_file)
    data_file=work.output/'datasets/manifest.json'
    data=read_json(data_file)
    quality_file=work.output/'datasets/quality_report.json'
    quality=read_json(quality_file)
    coverage=quality['certified_anchor_load_coverage']
    counts={key: value['anchors_reaching_threshold'] for key,value in coverage['channels'].items()}
    main_file=work.output/'checkpoints/main_manifest.json'
    main=read_json(main_file)
    freeze_file=work.output/'ablations/freeze_manifest.json'
    freeze=read_json(freeze_file)
    conditions_file=work.output/'ablations/conditions/comparison.json'
    conditions=read_json(conditions_file)
    baseline_file=work.output/'ablations/baseline_audit.json'
    figure_audit_file=work.output/'reports/figure_audit.json'
    units=read_json(work.output/'campaign_state.json')['work_units']
    for task,source in (('T43',baseline_file),('T70',figure_audit_file)):
        committed_source(task,source)
    training_corpus=calibration=None
    corpus_sources=[]
    if 'T24' in units:
        native_audit_file=work.output/'datasets/native_audit.json'
        for task,source in (('T24',data_file),('T25',quality_file),('T25',native_audit_file),('T34',main_file)):
            committed_source(task,source)
        check_digest(native_audit_file,quality['native_audit_sha256'])
        training_corpus=_training_corpus_evidence(data,quality,read_json(native_audit_file),main)
        training_corpus['evidence']=[evidence(data_file,'train','val','accepted'),
                                     evidence(quality_file,'modes_per_family','retained_difficult','validation_levels',
                                              'measured_pairwise_modes','diversity'),
                                     evidence(native_audit_file,'sample_size','outcomes'),evidence(main_file,'updates','dataset_hash')]
        corpus_sources.append(native_audit_file)
    if 'T44' in units:
        calibration_file=work.output/'ablations/physics_calibration.json'
        committed_source('T44',calibration_file)
        check_digest(calibration_file,freeze['physics_calibration_sha256'])
        audit_calibration=read_json(calibration_file)
        if audit_calibration['numerical_profile_sha256']!=freeze['numerical_profile_sha256']:
            raise ValueError('The calibration and registered planner use different numerical profiles')
        calibration=_physical_calibration_evidence(audit_calibration)
        calibration['evidence']=evidence(calibration_file,'records','comparison','absolute_tolerances')
        corpus_sources.append(calibration_file)
    paired_pose=bare_diagnostic=None
    terminal_sources=[]
    if 'B3_B4_B5_sampling_matches' in audit:
        protocol=work.output/'benchmarks/test96/frozen/protocol.json'
        frozen_outputs={Path(row['path']).resolve():row['sha256'] for row in units['T50']['outputs']}
        check_digest(protocol,frozen_outputs[protocol.resolve()])
        protocol_data=read_json(protocol)
        formal_cases=read_json(comparison_file)['cases']
        paired_pose=_paired_terminal_correction(formal_cases,protocol_data['hard_tolerances'])
        if paired_pose['requested_pairs']!=bare_pose['candidates']:
            raise ValueError('Paired terminal diagnostic differs from the registered request denominator')
        paired_pose.update(scope='TEST96_MATCHED_B3_B5_TERMINAL_DIAGNOSTIC',
                           evidence=[evidence(comparison_file,'cases'),evidence(protocol,'hard_tolerances'),
                                     evidence(audit_file,'B3_B4_B5_sampling_matches')])
        bare_diagnostic,references=_bare_terminal_diagnostic(formal_cases,protocol_data['inputs']['candidate_seeds'],
                                                            bare_pose,comparison_file.parent/'references')
        bare_diagnostic.update(scope='TEST96_REGISTERED_SEEDS_DESCRIPTIVE',
                               evidence=[evidence(comparison_file,'cases'),evidence(protocol,'inputs.candidate_seeds')])
        terminal_sources.extend([protocol,*references])
    figure_audit=read_json(figure_audit_file)
    for source in (analysis_file,comparison_file,budget_file,execution_file):
        check_digest(source,figure_audit['inputs_sha256'][str(source)])
    budget_analysis=read_json(budget_file)
    budget_time_limit=budget_analysis['failed_requests_time_limit_seconds']
    test96_figures=[]
    for stem,_,_ in _TEST96_PAPER_FIGURES:
        figure=work.output/'figures'/f'{stem}.pdf'
        check_digest(figure,figure_audit['figure_sha256'][str(figure)])
        test96_figures.append(figure)
    baseline=read_json(baseline_file)
    baseline_tasks=baseline['tasks']
    requested_pairs=len(baseline_tasks)*comb(baseline['candidates_per_method'],2)
    development_paths={}
    for name in ('B1','B2','B3','B4','B5'):
        pairs=[pair for row in baseline_tasks for pair in row['path_diversity'][name]]
        development_paths[name]=dict(observed_pairs=len(pairs),requested_pairs=requested_pairs,
            mean_max_joint_distance_rad=mean(pair['joint_path_max_rad'] for pair in pairs) if pairs else None,
            mean_max_tip_distance_m=mean(pair['tip_path_max_m'] for pair in pairs) if pairs else None)
    guidance_file=work.output/'ablations/guidance/comparison.json'
    check_digest(guidance_file, freeze['guidance_development_sha256'])
    guidance=read_json(guidance_file)
    mechanism_file=work.output/'ablations/guidance_contract.json'
    mechanism=read_json(mechanism_file)
    if guidance['selected_inloop'] != freeze['guidance']:
        raise ValueError('Manuscript guidance differs from the frozen development decision')
    guidance_development = {name:{field: row[field] for field in ('tasks','tasks_passed','candidates','candidate_passes')}
                            for name,row in guidance['methods'].items()}
    chosen_development = guidance_development[freeze['guidance']]
    post_development = guidance_development['G1']
    sampling=freeze['configuration']['budget']['sampling']
    transport=sampling['guidance_transport']
    transports={
        'retain_network_noise': r'The next state is $x_{k-1}=a_{k-1}\hat{x}_{0,g}+s_{k-1}\hat{\epsilon}_{network}$, where $\hat{\epsilon}_{network}=(x_k-a_k\hat{x}_{0})/s_k$.',
        'reconstruct_noise': r'The next state is $x_{k-1}=a_{k-1}\hat{x}_{0,g}+s_{k-1}\hat{\epsilon}_{g}$, where $\hat{\epsilon}_{g}=(x_k-a_k\hat{x}_{0,g})/s_k$ is reconstructed using the guided clean estimate.',
        'direct_ddim_state': r'We first form the unguided DDIM state $x_{k-1}^{u}=a_{k-1}\hat{x}_{0}+s_{k-1}\hat{\epsilon}_{network}$ and apply the bounded physical update directly to that state; its output becomes $x_{k-1}$.'}
    transport_text=transports[transport]
    execution_counts={}
    for name in analysis['methods']:
        rows=[row for row in executions['attempts'] if row['method']==name]
        selected=[row['result'] for row in rows if row['selected'] is not None]
        failed=[row for row in selected if row['execution_status']!='EXECUTION_VALID']
        gate_readings=[row['execution_gates'] for row in failed if row.get('execution_gates')]
        gate_failures=Counter(gate for gates in gate_readings for gate,passed in gates.items() if passed is False)
        execution_counts[name]=dict(
            task_groups=len(rows), selected=len(selected), not_run_no_plan=len(rows)-len(selected),
            execution_valid=len(selected)-len(failed),
            replay_valid=sum(row['replay_status']=='REPLAY_VALID' for row in selected),
            complete_chains=sum(row['execution_status']=='EXECUTION_VALID' and row['replay_status']=='REPLAY_VALID'
                                for row in selected),
            failed_executions_with_gate_readings=len(gate_readings), execution_gate_failures=dict(gate_failures),
            statuses=replay['counts'][name])
    selected_total=sum(row['selected'] for row in execution_counts.values())
    if selected_total != executions['native_requests'] or selected_total != replay['requested']:
        raise ValueError('Manuscript execution denominator differs from the audited requests')
    b5_execution=execution_counts['B5']
    execution_status=('NOT_EVALUATED_NO_VALID_PLAN' if not b5_execution['selected'] else
                      'OBSERVED_COMPLETE_CHAIN' if b5_execution['complete_chains'] else 'NO_COMPLETE_CHAIN_OBSERVED')
    native_quality=_native_execution_quality(executions['attempts'],analysis['methods'])
    application_sources=[]
    applications={}
    for _, name in APPLICATION_TASKS:
        reports=_application_reports(work.output,name)
        if reports:
            path=reports[-1]
            result=read_json(path)
            applications[name]=dict(status=result['native_outcomes'],
                                    application_retry=result.get('application_retry',0),
                                    history=[evidence(prior,'native_outcomes') for prior in reports],
                                    trajectory_evidence=result.get('trajectory_evidence'),
                                    network_condition=result.get('network_condition'),
                                    trained_on_waypoint_extensions=result.get('trained_on_waypoint_extensions'),
                                    contact_model=result.get('contact_model'),
                                    evidence=evidence(path,'native_outcomes','trajectory_evidence','network_condition',
                                                      'trained_on_waypoint_extensions','contact_model'))
            application_sources.extend(reports)
            for field in ('application_protocol','previous_result'):
                if result.get(field) is not None:
                    application_sources.append(Path(result[field]['path']))
        else:
            applications[name]=dict(status='NOT_REPORTED', evidence=None)
    sections=work.root/'paper/sections'
    method=sections/'v2_method.tex'
    selected_guidance=freeze['guidance'].replace('_',r'\_')
    method_text=r'''\section{Task-consistent residual prior}
For each task family we retain a public initial snapshot, two terminal world poses, a duration, and scene geometry. We obtain the targets from an offline synthetic witness and construct motion modes from a separately computed public reference. The candidate modes include synchronous motion, continuum-first and rigid-first schedules, low-frequency perturbations, reaction-coordinated offsets, and randomized intermediate joint offsets. Bounded endpoint updates target the same two world poses across modes. The same public endpoint provider supplies the auxiliary hint during training and on new tasks.

The initial-base-frame tokens encode task geometry and the initial momentum at the base origin. We use $C=C_{\mathrm{ref}}+Nz$ with 24 cubic B-spline control points and 323 free coordinates. The 306 interior coordinates have zero terminal displacement. The remaining 17 coordinates can correct the joint endpoint. All three condition variants share the same reference and train a $v$-prediction model. The exact-task variant has no explicit hint token and still uses the shared reference.

We apply the same full-coordinate physical update during or after DDIM sampling. Each update has a control-space trust region and checks feasibility before motion quality. Independent native validation evaluates the generated trajectory. Pareto sorting uses the feasible set, and the frozen scalar score resolves remaining choices.
'''+f'\nThe selected full-scale checkpoint uses condition variant {main["model"]}. The registered denoising intervention is {selected_guidance}, with {tex(sampling["guidance_placement"])} placement and {tex(transport)} transport. '+transport_text+'\n'
    exp=sections/'v2_experiments.tex'
    hint_effect=hint['paired_contrasts']['H1_minus_H0_bare']['near']
    corpus_text=[]
    if training_corpus:
        retained=training_corpus['retained_trajectories']
        slots=training_corpus['processed_family_slots']
        modes=training_corpus['modes_per_family']
        labels=training_corpus['validation_levels']
        audit_result=training_corpus['native_audit']
        diversity=training_corpus['median_pairwise_path_difference']
        corpus_text.extend([r'\paragraph{Training paths and physical screening}',
            f'Generation processed {slots["TRAIN"]} training and {slots["VAL"]} validation family slots and retained '
            f'{retained["TRAIN"]} and {retained["VAL"]} trajectories, respectively. '
            f'{modes.get("6",0)} families retained six paths and {training_corpus["retained_difficult_families"]} '
            f'difficult families retained fewer than four. {modes.get("0",0)} slots had no retained path. '
            f'The dataset contains {labels.get("PLAN_VALID",0)} natively accepted and {labels.get("SCREEN_VALID",0)} screened paths. '
            f'An audit of the screened paths obtained strict native passes for {audit_result["outcomes"].get("PLAN_VALID",0)}/'
            f'{audit_result["checked"]} sampled paths. The normalizer used {training_corpus["normalization_fit_rows"]} training rows. '
            f'The final model ran for {training_corpus["updates"]} training updates. '
            f'Across {training_corpus["measured_within_family_pairs"]} measured within-family path pairs, the medians of the '
            f'maximum differences were {diversity["joint_path_max_rad"]:.3f} rad in joint coordinates, '
            f'{diversity["tip_path_max_m"]:.3f} m in tip position and {diversity["base_path_max_rotation_rad"]:.4f} rad '
            'in base orientation.', ''])
    if calibration:
        maxima=calibration['maxima']
        tested=calibration['durations_seconds']
        durations=', '.join(f'{value:g}' for value in tested)
        corpus_text.extend([r'\paragraph{Numerical agreement}',
            f'The differentiable and native implementations evaluated the same reduced equations on one normalized '
            f'stationary-start path scaled to {durations} seconds. The largest differences in generalized position '
            f'and velocity components were '
            f'{scientific(maxima["qpos_difference"])} and {scientific(maxima["qvel_difference"])}, respectively. '
            f'The maximum torque difference across {calibration["drive_channels"]} drive channels was '
            rf'{scientific(maxima["max_actuator_difference_nm"])}~N\,m. All {len(tested)} durations satisfied the frozen propagation, '
            'momentum and torque tolerances on the common grid.', ''])
    lines=[r'\section{Registered task-consistent experiments}',
           f'The final dataset contains {data["train"]["families"]} training families and {data["val"]["families"]} validation families, with {data["accepted"]} retained trajectories.',
           *corpus_text,
           f'Across {coverage["anchors"]} certified reference motions, {counts["velocity"]} reached the '
           f'{coverage["threshold"]:.2f} fraction of the velocity limit, {counts["acceleration"]} reached that fraction of '
           f'the acceleration limit, and {counts["torque"]} reached that fraction of the strict torque limit.',
           f'In the {hint["independent_tasks"]}-task development diagnostic, H1 changed unguided near-envelope coverage by '
           f'{100*hint_effect["difference"]:+.2f} percentage points with a 95\\% interval '
           f'[{100*hint_effect["ci95"][0]:+.2f}, {100*hint_effect["ci95"][1]:+.2f}]. '
           rf'The registered development decision selected {hint_decision["strategy"]} (Fig.~\ref{{fig:v2-hint16}}).',
           r'\begin{figure}[t]\centering',
           r'\includegraphics[width=.94\linewidth]{'+hint_figure_relative+'}',
           r'\caption{'+HINT16_CAPTION+' The strict pass counts were '
           + ' and '.join(f'{row["strict_passes"]}/{row["unguided_candidates"]} ({label})'
                          for label,row in hint_figure_source['metrics'].items()) + '.}',
           r'\label{fig:v2-hint16}', r'\end{figure}',
           'The independent Test96 suite fixes 96 tasks in four strata and three candidate seeds per method. The design compares six methods with a shared native verifier. A planning result requires both tips within 5 mm and one degree with all frozen physical gates satisfied.', '',
           r'\begin{table}[t]\centering',r'\caption{Strict planning acceptance on the registered Test96 suite.}',
           r'\label{tab:v2-test96}',r'\begin{tabular}{lrr}\toprule Method & Candidates & Tasks \\ \midrule']
    for name,row in analysis['methods'].items():
        lines.append(f'{name} & {row["candidate_passes"]}/{row["candidates"]} & {row["tasks_passed"]}/{row["tasks"]} \\\\')
    lines.extend([r'\bottomrule\end{tabular}',r'\end{table}','',
                  rf'The approximate terminal envelope requires both tips within {bare_pose["position_envelope_mm"]:g}\,mm '
                  rf'and \({bare_pose["orientation_envelope_deg"]:g}^\circ\). '
                  f'B3 reached it in {bare_pose["near"]}/{bare_pose["candidates"]} requests '
                  f'with a registered research target of {100*bare_target["target"]:g}\\%. '
                  r'Table~\ref{tab:v2-terminal-coverage} counts all requests, including unmeasured poses.',
                  r'\begin{table}[t]\centering\small',
                  r'\caption{Test96 terminal pose coverage. The three miss columns count measured poses outside the approximate envelope.}',
                  r'\label{tab:v2-terminal-coverage}',
                  r'\begin{tabular}{lrrrrr}\toprule Method & Near & Pos. only & Rot. only & Both & Unmeasured \\ \midrule'])
    for name,pose in pose_coverage.items():
        counts_by_gate=pose['outcomes']
        misses=' & '.join(str(counts_by_gate.get(kind,0)) for kind in
                          ('position_only','orientation_only','position_and_orientation','unmeasured_pose'))
        lines.append(f'{name} & {pose["near"]}/{pose["candidates"]} & {misses} \\\\')
    lines.extend([r'\bottomrule\end{tabular}\end{table}',''])
    if bare_diagnostic:
        public=bare_diagnostic['public_estimate']
        lines.extend([r'\paragraph{Unguided terminal coverage by seed}',
                      f'The public estimate reached the same envelope on its coarse floating-base reference in '
                      f'{public["near"]}/{public["tasks"]} tasks, with {public["measured"]} estimates available. '
                      'Independent native validation measures the subsequently sampled B3 splines. The position and '
                      'orientation statistics below take the maximum over the two tips for each candidate.'])
        for row in bare_diagnostic['by_seed']:
            sentence = (f'Seed {row["seed"]} gave {row["near"]}/{row["requests"]} approximate matches '
                        f'with {row["measured_poses"]}/{row["requests"]} measured poses.')
            if row['measured_poses']:
                sentence += (rf' The median errors were {row["median_position_mm"]:.2f}\,mm and '
                             rf'\({row["median_rotation_deg"]:.2f}^\circ\).')
            lines.append(sentence)
        lines.extend(['The seed breakdown describes the fixed noise draws shared across the registered tasks.', ''])
    if paired_pose:
        lines.append(f'The matched B3 to B5 terminal diagnostic has measurements for {paired_pose["measured_pairs"]}/'
                     f'{paired_pose["requested_pairs"]} candidate pairs. '
                     f'{paired_pose["entered_strict_pose"]} moved from outside to within both strict terminal tolerances. '
                     f'{paired_pose["entered_and_passed"]} of those passed every native gate. '
                     'B5 includes additional physical calls on the matched initial noise and DDIM schedule.')
        remaining=paired_pose['rejection_gates_after_pose_alignment']
        if remaining:
            counts=', '.join(f'{tex(status_label(name))} ({count})' for name,count in sorted(remaining.items()))
            rejected=paired_pose['entered_strict_pose']-paired_pose['entered_and_passed']
            lines.append(f'The {rejected} remaining rejections after pose alignment include {counts}. '
                         'Each candidate can fail more than one gate.')
    lines.extend(['',
                  'Each optimized request has up to 12 gradient evaluations, 12 local metric refreshes, and 36 physical cost evaluations. The shared endpoint computation is accounted for separately and charged once to each method clock.',
                  'The primary contrasts use independent-task stratified paired intervals and two Holm-adjusted tests.', ''])
    for name, measured in observation_coverage.get('methods', {}).items():
        lines.append(f'{name} recorded {measured["strict_verdict_candidates"]}/{measured["candidate_requests"]} independent '
                     f'candidate verdicts, {measured["infrastructure_candidates"]} infrastructure failures, and '
                     f'{measured["registered_budget_limited_candidates"]} registered budget-limited requests.')
    for label in ('B4_minus_B2','B5_minus_B4'):
        row=analysis['primary_paired_contrasts'][label]
        display=label.replace('_minus_',r'$-$')
        low,high=row['ci95']
        probability=row['holm_p_value']
        probability_tex=f'{probability:.4f}'
        if 0 < probability < 0.0001:
            mantissa,exponent=f'{probability:.3e}'.split('e')
            probability_tex=rf'{mantissa}\times 10^{{{int(exponent)}}}'
        lines.append(f'{display} changes strict candidate acceptance by {100*row["difference"]:+.2f} percentage points '
                     f'with a 95\\% interval [{100*low:+.2f}, {100*high:+.2f}] and Holm-adjusted $p={probability_tex}$.')
        if label in contrast_coverage:
            lines.append(criterion_summary[label])
    budget_caps=budget_analysis.get('by_update_cap')
    if budget_caps:
        b2,b4,b5=(', '.join(str(budget_caps[cap][method]['candidate_passes']) for cap in ('6','12','24'))
                  for method in ('B2','B4','B5'))
        reference=budget_caps['6']['B2']
        b5_base,b5_long=(budget_caps[cap]['B5'] for cap in ('12','24'))
        lines.extend(['',
                      f'On the {reference["tasks"]} preregistered budget tasks, the 6, 12, and 24 update caps '
                      f'yielded {b2} strict passes for B2, {b4} for B4, and {b5} for B5 '
                      f'out of {reference["candidates"]} candidate requests per method and cap in that order.',
                      f'B5 had a strict pass on {b5_base["tasks_passed"]}/{b5_base["tasks"]} tasks at 12 updates and '
                      f'{b5_long["tasks_passed"]}/{b5_long["tasks"]} at 24 updates. Its limited mean first-pass times '
                      f'were {b5_base["limited_mean_first_valid_seconds"]:.2f} and '
                      f'{b5_long["limited_mean_first_valid_seconds"]:.2f} s respectively.'])
    lines.extend(['',
                  r'Figure~\ref{fig:v2-registered-planning} shows strict acceptance and the task-cluster intervals. '
                  r'Figures~\ref{fig:v2-budget} and~\ref{fig:v2-controlled-budgets} give the physical-budget and time comparisons. '
                  r'Figures~\ref{fig:v2-failure-gates} and~\ref{fig:v2-motion-quality} show recorded failure gates and accepted motion quality.'])
    for figure,(_,label,caption) in zip(test96_figures,_TEST96_PAPER_FIGURES):
        relative=Path(os.path.relpath(figure,work.root/'paper')).as_posix()
        lines.extend([r'\begin{figure}[tbp]\centering',
                      r'\includegraphics[width=.94\linewidth]{'+relative+'}',
                      r'\caption{'+caption.format(deadline=budget_time_limit)+'}',
                      r'\label{fig:'+label+'}',r'\end{figure}'])
    lines.extend(['', 'The condition comparison is a development-set selection study. M0 is a historical checkpoint reference; M1--M3 share the public residual reference. M2 removes the explicit hint token, so this comparison measures the marginal effect of explicit condition tokens, not the absence of all hint information.',
                  r'\begin{table}[t]\centering',r'\caption{Development condition comparison; these are not Test96 results.}',
                  r'\begin{tabular}{lrr}\toprule Variant & Bare near & Guided strict \\ \midrule'])
    for name,row in conditions['summary'].items():
        lines.append(f'{tex(name)} & {row["bare_near"]}/{row["bare_requested"]} & '
                     f'{row["strict_guided_candidates"]}/{row["guided_requested"]} \\\\')
    lines.extend([r'\bottomrule\end{tabular}\end{table}',
                  f'A separate audit of {len(baseline_tasks)} development tasks measured pairwise maximum joint and '
                  'tip distances on a common time grid. The comparison uses final candidates, including rejected candidates. '
                  'B3 contributes unguided outputs. B1, B2, B4, and B5 contribute their physically refined outputs.',
                  r'\begin{table}[t]\centering',
                  r'\caption{Final-candidate spread on the development tasks. The two distance columns average the pairwise maxima.}',
                  r'\label{tab:v2-development-paths}',
                  r'\begin{tabular}{lrrr}\toprule Method & Pairs & Joint (rad) & Tip (m) \\ \midrule'])
    for name,row in development_paths.items():
        joint,tip=row['mean_max_joint_distance_rad'],row['mean_max_tip_distance_m']
        distances=f'{joint:.3f} & {tip:.3f}' if row['observed_pairs'] else '-- & --'
        lines.append(f'{name} & {row["observed_pairs"]}/{row["requested_pairs"]} & {distances} \\\\')
    lines.extend([r'\bottomrule\end{tabular}\end{table}',
                  'The mechanism audit records nonfinal physical updates and subsequent network consumption separately from performance. '
                  f'The verified intervention modes were {", ".join(map(tex,mechanism["verified_nonfinal_modes"]))}. '
                  'Observed mechanism use alone does not establish a learned-prior or timing advantage.', '',
                  'The development selection ranked within-denoising configurations by strict task passes, then strict candidate passes and registered order. '
                  f'{selected_guidance} passed {chosen_development["tasks_passed"]}/{chosen_development["tasks"]} tasks and '
                  f'{chosen_development["candidate_passes"]}/{chosen_development["candidates"]} candidates. '
                  f'Post-sampling optimization G1 passed {post_development["tasks_passed"]}/{post_development["tasks"]} tasks and '
                  f'{post_development["candidate_passes"]}/{post_development["candidates"]} candidates on the same development set.', '',
                  r'\begin{table}[t]\centering',r'\caption{Native execution and independent replay on Test96; a complete chain requires both on the same selected plan.}',
                  r'\begin{tabular}{lrrrrr}\toprule Method & Selected & No plan & Execution valid & Replay valid & Complete chains \\ \midrule'])
    for name,row in execution_counts.items():
        lines.append(f'{name} & {row["selected"]} & {row["not_run_no_plan"]} & '
                     f'{row["execution_valid"]} & {row["replay_valid"]} & {row["complete_chains"]} \\\\')
    lines.extend([r'\bottomrule\end{tabular}\end{table}',
                  'Replay consistency is not itself task success: a failed execution may also be replayed consistently. '
                  'Methods with no selected plan have no execution observation; no execution success rate is defined for a zero denominator.'])
    for name,row in execution_counts.items():
        statuses=' '.join(f'{phase.capitalize()} recorded '
                          + ', '.join(f'{status_label(status)} ({count})' for status,count in sorted(values.items()))+'.'
                          for phase,values in row['statuses'].items())
        lines.extend(['',f'{name} outcomes. {statuses}'])
        execution_failures=row['selected']-row['execution_valid']
        if execution_failures:
            lines.append(f'Gate readings cover {row["failed_executions_with_gate_readings"]}/{execution_failures} '
                         'failed execution requests.')
        if row['execution_gate_failures']:
            gates=', '.join(f'{status_label(gate)} ({count})' for gate,count in sorted(row['execution_gate_failures'].items()))
            lines.append(f'Failed gates include {gates}. A request can fail multiple gates.')
    if any(row['full_horizons'] for row in native_quality['by_method'].values()):
        quality_fields=('terminal_position_mm','terminal_rotation_deg','q67_peak_tracking_deg',
                        'minimum_clearance_mm','peak_raw_torque_percent')
        lines.extend(['',r'\begin{table}[t]\centering',
                      r'\caption{Medians over completed native horizons with quality readings, including executions that failed acceptance. '
                      'Terminal errors are the larger of the two tip errors. Joint tracking is the peak absolute '
                      'error across the 67 low-level joints. Torque is the peak raw command relative to the channel limit.}',
                      r'\begin{tabular}{lrrrrrr}\toprule Method & Measured/selected & Tip (mm) & Tip (deg) & Joint (deg) '
                      r'& Gap (mm) & Torque (\%) \\ \midrule'])
        for name,row in native_quality['by_method'].items():
            medians = [f'{row["summaries"][key]["median"]:.3f}' for key in quality_fields] if row['full_horizons'] else ['--']*len(quality_fields)
            lines.append(' & '.join([name,f'{row["full_horizons"]}/{row["selected_requests"]}',*medians])+r' \\')
        lines.extend([r'\bottomrule\end{tabular}\end{table}',
                      'Per-task readings and their coverage, including base excursion and linear and angular momentum '
                      'residuals, are recorded in the native execution quality artifact.'])
        quality_pair=native_quality['paired_b5_minus_b2']
        if quality_pair['common_tasks']:
            gap=quality_pair['median_paired_differences']['terminal_position_mm']
            lines.append(f'B2 and B5 both recorded full-horizon measurements on {len(quality_pair["common_tasks"])} common tasks. '
                         f'The median paired difference in maximum tip position error (B5 minus B2) was {gap:+.3f} mm '
                         'on those tasks.')
    for name,row in applications.items():
        if isinstance(row['status'], dict):
            outcome=', '.join(f'{status_label(key)} {status_label(value)}' for key,value in row['status'].items()
                              if key in ('plan_status','execution_status','replay_status'))
            lines.extend(['',f'The {status_label(name)} application records {outcome}.'])
        else:
            lines.extend(['',f'The {status_label(name)} application has no committed outcome ({status_label(row["status"])}).'])
    lines.extend(['','The applications use contact-free simulation. The waypoint protocol supplies the trained network with '
                  'terminal-pair conditions and gives the physical objective the intermediate targets at inference. '
                  'Checkpoint training uses terminal tasks.',
                  r'The final claim matrix records source paths, JSON fields, and SHA256 identities alongside the preserved T55 planning matrix.'])
    exp_text='\n'.join(lines)+'\n'
    conclusion=sections/'v2_conclusion.tex'
    executions_valid=sum(row['execution_valid'] for row in execution_counts.values())
    replays_valid=sum(row['replay_valid'] for row in execution_counts.values())
    s5=analysis['methods']['B5']
    if not b5_execution['selected']:
        chain_statement='B5 produced no selected plan, so its native execution and full-chain success are unobserved; no B5 planning-to-execution success is established.'
    elif b5_execution['complete_chains']:
        chain_statement=(f'B5 completed {b5_execution["complete_chains"]} native-execution and full-replay chains '
                         f'among {b5_execution["selected"]} selected plans. This establishes those observed chains only.')
    else:
        chain_statement=(f'B5 had {b5_execution["selected"]} selected plans but no plan passed both native execution and full replay; '
                         'no B5 planning-to-execution success is established.')
    conclusions=['\\section{Task-consistent evaluation summary}',
                 f'The selected denoising method passed {s5["candidate_passes"]} of {s5["candidates"]} requests on Test96, covering {s5["tasks_passed"]} of {s5["tasks"]} tasks.',
                 chain_statement]
    if selected_total:
        conclusions.append(f'Across all methods, {executions_valid} of {selected_total} selected plans passed native tracking, and {replays_valid} had a full matching independent replay. These separate totals do not imply that the same plans passed both stages.')
    else:
        conclusions.append('No method produced a selected plan. Native execution was not evaluated because no valid plan was available; an execution success rate is undefined.')
    conclusions.extend(criterion_summary.values())
    conclusions.append('The physical validation scope is adaptive numerical verification in a contact-free simulation model, not a proof of continuous-time collision or dynamic feasibility. Application outcomes and missing observations are reported separately above. Historical V1 successes do not alter these V2 denominators or conclusions.')
    conclusion_text='\n\n'.join(conclusions)+'\n'
    abstract=sections/'v2_abstract.tex'
    total_requests=sum(row['candidates'] for row in analysis['methods'].values())
    advantage_text=' '.join(criterion_summary.values())
    abstract_text=('We evaluate a task-consistent diffusion prior and bounded physical refinement for free-floating hybrid dual-arm motion. '
                   f'The dataset retains {data["accepted"]} trajectories from {data["train"]["families"]} training and '
                   f'{data["val"]["families"]} validation families. The registered Test96 study contains {s5["tasks"]} independent tasks, '
                   f'six methods, and {total_requests} candidate requests. Bare diffusion reaches the approximate terminal envelope for '
                   f'{bare_pose["near"]}/{bare_pose["candidates"]} requests. B5 passes strict planning validation for '
                   f'{s5["candidate_passes"]}/{s5["candidates"]} requests and {s5["tasks_passed"]}/{s5["tasks"]} tasks. '
                   +advantage_text+' '+chain_statement+
                   ' The evaluation is numerical and contact-free; historical V1 development results are reported separately.\n')
    claims_file=work.output/'reports/claim_matrix_final.json'
    native_quality_file=work.output/'reports/native_execution_quality.json'
    _write_frozen(native_quality_file,dict(
        scope='REGISTERED_TEST96_FULL_NATIVE_HORIZONS',native_requests=selected_total,
        execution_manifest_sha256=digest(execution_file),replay_report_sha256=digest(replay_file),**native_quality))
    hint_metrics=hint_figure_source['metrics']
    claim_matrix=dict(
        schema='ffgd_v2_final_claim_matrix_v1', t55_planning_matrix=evidence(t55_file),
        claims=dict(
            hint=dict(scope='HINT16_DEV_WITH_V1_CHECKPOINT', strategy=hint_decision['strategy'],
                      status='OBSERVED_DEV_APPROXIMATION_IMPROVEMENT' if hint_effect['difference']>0 else 'NO_DEV_APPROXIMATION_IMPROVEMENT',
                      independent_tasks=hint['independent_tasks'], metrics=hint_metrics, paired_near=hint_effect,
                      limitation='Near-envelope coverage is not strict feasibility or formal V2 generalization.',
                      evidence=[evidence(hint_file,'paired_contrasts.H1_minus_H0_bare.near'),
                                evidence(hint_figure_receipt,'metrics'),evidence(hint_decision_file,'strategy','scope')]),
            learning=dict(scope='REGISTERED_TEST96_B4_MINUS_B2',
                          status=contrast_status['B4_minus_B2'],
                          observation_coverage=contrast_coverage.get('B4_minus_B2'),
                          effect=analysis['primary_paired_contrasts']['B4_minus_B2'],
                          denominators={key:dict(candidates=analysis['methods'][key]['candidates'], tasks=analysis['methods'][key]['tasks'])
                                        for key in ('B4','B2')},
                          condition_development=conditions['summary'],
                          training_corpus=training_corpus,
                          formal_terminal_coverage=dict(scope='TEST96_APPROXIMATE_TERMINAL_POSE_ALL_REQUESTS',
                              methods=pose_coverage,bare_target=bare_target,bare_diagnostic=bare_diagnostic,
                              evidence=evidence(analysis_file,'research_targets.bare_approximate_pose_rate',
                                                *(f'methods.{name}.approximate_pose' for name in pose_coverage))),
                          development_path_diversity=dict(scope='DEVELOPMENT_FINAL_CANDIDATES',
                              tasks=len(baseline_tasks), includes_rejected_candidates=True, methods=development_paths,
                              evidence=evidence(baseline_file,'tasks.path_diversity','candidates_per_method')),
                          limitation='M1--M3 share a reference; token ablation is not removal of all hint information. M0 is historical.',
                          evidence=[evidence(analysis_file,'primary_paired_contrasts.B4_minus_B2',
                                             *(['observation_coverage.primary_contrasts.B4_minus_B2']
                                               if 'B4_minus_B2' in contrast_coverage else [])),
                                    evidence(conditions_file,'summary')]),
            denoising=dict(scope='REGISTERED_TEST96_B5_MINUS_B4',
                           status=contrast_status['B5_minus_B4'],
                           observation_coverage=contrast_coverage.get('B5_minus_B4'),
                           effect=analysis['primary_paired_contrasts']['B5_minus_B4'],selected=freeze['guidance'], sampling=sampling,
                           development_acceptance=guidance_development,
                           matched_terminal_correction=paired_pose,
                           denominators={key:dict(candidates=analysis['methods'][key]['candidates'], tasks=analysis['methods'][key]['tasks'])
                                         for key in ('B5','B4')},
                           verified_nonfinal_modes=mechanism['verified_nonfinal_modes'],
                           mechanism_status=('OBSERVED_NONFINAL_CONSUMPTION' if freeze['guidance'].split('_')[0]
                                             in mechanism['verified_nonfinal_modes'] else 'UNOBSERVED'),
                           limitation='Mechanism consumption and a statistical timing advantage are different observations.',
                           evidence=[evidence(analysis_file,'primary_paired_contrasts.B5_minus_B4',
                                              *(['observation_coverage.primary_contrasts.B5_minus_B4']
                                                if 'B5_minus_B4' in contrast_coverage else [])),
                                     evidence(freeze_file,'guidance','configuration.budget.sampling'),
                                     evidence(mechanism_file,'verified_nonfinal_modes','probes'),
                                     evidence(guidance_file,'selected_inloop','methods')]),
            execution=dict(scope='REGISTERED_TEST96_SELECTED_PLANS',status=execution_status,
                           native_requests=selected_total, methods=execution_counts, applications=applications,
                           limitation='A complete chain is EXECUTION_VALID and REPLAY_VALID on the same B5 attempt; no-selection is unobserved, not execution failure or success.',
                           evidence=[evidence(execution_file,'attempts','native_requests'),evidence(replay_file,'counts','requested'),
                                     evidence(native_quality_file,'by_method','paired_b5_minus_b2')])) ,
        numerical_calibration=calibration,
        limitations=dict(physical_validation='ADAPTIVE_NUMERICAL_CONTACT_FREE', continuous_time_proof=False,
                         formal_quality=analysis.get('research_targets',{}), historical_v1_not_formal_v2=True))
    report=work.output/'reports/manuscript_evidence.json'
    historical_sections=[sections/name for name in ('00_abstract.tex','01_introduction.tex','02_related_work.tex',
                          '03_system_model.tex','04_method.tex','05_experiments.tex','06_discussion.tex',
                          '07_conclusion.tex','08_appendix.tex')]
    paper_assets=(work.root/'paper/references.bib',*sorted(
        file for file in (work.root/'paper/figures').iterdir() if file.is_file()))
    sources=(analysis_file,comparison_file,budget_file,execution_file,hint_file,hint_decision_file,hint_figure,hint_figure_receipt,
             data_file,quality_file,main_file,freeze_file,conditions_file,baseline_file,audit_file,t55_file,replay_file,
             guidance_file,mechanism_file,figure_audit_file,*test96_figures,*application_sources,*historical_sections,
             *paper_assets,*terminal_sources,*corpus_sources,native_quality_file)
    manuscripts={method:method_text, exp:exp_text, conclusion:conclusion_text, abstract:abstract_text}
    shared_sections = (sections/'02_related_work.tex', sections/'03_system_model.tex')
    main_tex = work.root/'paper/main.tex'
    manuscript_hashes={str(file):sha256(contents.replace('\n',os.linesep).encode('utf-8')).hexdigest()
                       for file,contents in manuscripts.items()}
    manuscript_hashes.update({str(file):digest(file) for file in (main_tex, *shared_sections)})
    _write_frozen(claims_file,claim_matrix)
    source_hashes={str(file):digest(file) for file in sources}
    source_hashes.update(native_quality['source_results_sha256'])
    _write_frozen(report,dict(source_hashes=source_hashes,
                              manuscript_hashes=manuscript_hashes, final_claim_matrix=evidence(claims_file),
                              hint_near_gain=hint['paired_contrasts']['H1_minus_H0_bare']['near']['difference'],
                              condition_summary=conditions['summary'],native_valid=executions_valid,replays_valid=replays_valid,
                              b5_execution=execution_counts['B5'], historical_v1_scope='SEPARATE_APPENDIX'))
    for file,contents in manuscripts.items():
        _atomic_text(file,contents)
    return done([report,claims_file,native_quality_file,method,exp,conclusion,abstract,main_tex,*shared_sections],
                'V2 摘要、方法、实验、结论与四类证据按真实分母发布；V1 保留为历史附录')


def _compile_manuscript(work):
    paper=work.root/'paper'
    output=work.output/'reports/paper_build'
    evidence_file=work.output/'reports/manuscript_evidence.json'
    evidence=read_json(evidence_file)
    inputs={**evidence['source_hashes'],**evidence['manuscript_hashes'],str(evidence_file):digest(evidence_file)}
    for file,expected in inputs.items():
        check_digest(file,expected)
    receipt=output/'receipt.json'
    if receipt.is_file():
        saved=read_json(receipt)
        if inputs!=saved['inputs_sha256']:
            raise ValueError(f'Paper build inputs differ from the committed source: {receipt}')
        for file,expected in saved['artifact_sha256'].items():
            check_digest(file,expected)
        return receipt
    output.mkdir(parents=True,exist_ok=True)
    outdir=Path(os.path.relpath(output,paper)).as_posix()
    compiler=shutil.which('latexmk')
    command=[compiler or 'latexmk','-pdf','-interaction=nonstopmode','-halt-on-error',f'-outdir={outdir}','main.tex']
    if compiler is None:
        _write_frozen(receipt,dict(status='SOURCE_READY_PDF_TOOL_UNAVAILABLE',inputs_sha256=inputs,
                                   command=command,artifact_sha256={}))
        return receipt
    console=output/'compile.log'
    completed=subprocess.run(command,cwd=paper,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=240)
    _atomic_text(console,completed.stdout+completed.stderr)
    if completed.returncode:
        raise ValueError(f'Full manuscript compilation failed: {console}')
    pdf,tex_log=output/'main.pdf',output/'main.log'
    log=tex_log.read_text(encoding='utf-8',errors='replace')
    pages=re.search(r'Output written on [\s\S]*?\((\d+) pages?[,)]',log)
    undefined=re.search(r'(?im)^!|There were undefined (?:references|citations)|(?:Citation|Reference) [^\n]* undefined',log)
    with pdf.open('rb') as file:
        if file.read(4)!=b'%PDF' or pages is None or undefined:
            raise ValueError(f'Full manuscript compilation has unresolved output or references: {tex_log}')
    figures_and_logs=(pdf,console,tex_log,output/'main.blg')
    _write_frozen(receipt,dict(status='BUILT',inputs_sha256=inputs,command=command,pdf=str(pdf),
                               pages=int(pages[1]),overfull_boxes=len(re.findall(r'Overfull \\[hv]box',log)),
                               artifact_sha256={str(file):digest(file) for file in figures_and_logs}))
    return receipt


def _reproduction_execution(folder, stage, options, backend, *, campaign_output, config_sha256):
    """Bind fresh or cached native evidence to this reproduction request."""
    from .spec_execution import _audit_native_attempt, _runtime_path

    check_digest(options, config_sha256)
    result = _execution_result(folder, stage, options, backend, campaign_output=campaign_output)
    check_digest(options, config_sha256)
    attempt = dict(planning_run=stage['run'], selected=stage['selection'], result=result)
    _audit_native_attempt(folder, _runtime_path(folder, campaign_output), attempt, options)
    if result.get('recorded_trace'):
        provenance = read_json(Path(result['execution_run'])/'provenance.json')
        if provenance['physics_substeps'] != read_json(options).get('physics_substeps', 1):
            raise ValueError('Reproduction execution used a different frozen physics configuration')
    return result


def _reproduction_execution_verdict(original, reproduced):
    keys = ('execution_status','replay_status')
    expected = {key:original[key] for key in keys} if original is not None else None
    actual = {key:reproduced[key] for key in keys}
    complete = dict(execution_status='EXECUTION_VALID',replay_status='REPLAY_VALID')
    return dict(original=expected, reproduced=actual, full_chain=actual==complete,
                original_full_chain_reproduced=(actual==complete if expected==complete else None))


def verify_reproduction(work):
    from .campaign import BlockedWork
    from ffgd_v2_guidance_ablation import run_budgeted_case
    from ffgd_v2_test96 import analyze

    analysis_file,comparison_file,_,_= _report_paths(work)
    directory,config,_,freeze,plan,backend,policy=_study(work)
    comparison=read_json(comparison_file)
    prior=read_json(analysis_file)
    recomputed=analyze(comparison['cases'],config,registered_protocol=True)
    if recomputed['primary_paired_contrasts']!=prior['primary_paired_contrasts']:
        raise ValueError('Formal paired statistics changed on independent recomputation')
    report_dir=work.output/'reports'
    baseline=read_json(work.output/'baseline/manifest.json')
    historical={row['path']:check_digest(row['path'],row['sha256']) for row in baseline['inputs'].values()
                if row['state']=='PRESENT'}
    previous=read_json(work.output/'baseline/resume_test.json')
    if previous['actual_process_exit_codes']!=[91,0,0]:
        raise ValueError('Scheduler restart proof is incomplete')
    execution_manifest = read_json(work.output/'executions/test96/manifest.json')
    execute_config = work.output/'executions/test96/execution_config.json'
    check_digest(execute_config, execution_manifest['execution_config_sha256'])
    executions = execution_manifest['attempts']
    selected = _reproduction_case(comparison['cases'], executions)
    run_folder=report_dir/'reproduction_run'
    negative = None
    scope = 'FORMAL_STRICT_PASS'
    if selected is None:
        dev_dir=work.output/'ablations/guidance'
        dev=read_json(dev_dir/'comparison.json')
        selected=next((case for case in dev['cases'] if case['stages'][freeze['guidance']]['selection'] is not None),None)
        if selected is None:
            insufficient = _formal_b5_observation_limit(work.output)
            if insufficient is not None:
                limit = report_dir/'reproduction_limit.json'
                _write_frozen(limit, dict(scope='FORMAL_INSUFFICIENT_B5_PHYSICAL_EVIDENCE',
                                          source=str(insufficient), source_sha256=digest(insufficient),
                                          formal_statistics_reproduced=True, unchanged_historical_assets=historical))
                raise BlockedWork(f'正式 B5 缺少可复现的独立物理判定，无法核验规划成功或严格拒绝。证据 {limit}')
            negative, _ = _formal_no_b5_evidence(work.output)
            selected, rejection_index = _first_reproducible_rejection(comparison['cases'])
            if selected is None:
                limit = report_dir/'reproduction_limit.json'
                _write_frozen(limit, dict(scope='FORMAL_NEGATIVE_NO_COMPLETE_CANDIDATE_TRACE',
                                          source_sha256=digest(negative), source=str(negative),
                                          formal_statistics_reproduced=True, unchanged_historical_assets=historical))
                raise BlockedWork(f'正式 B5 没有可独立复现的完整验收拒绝轨迹。证据 {limit}')
            scope = 'FORMAL_NEGATIVE_RESULT'
        else:
            scope = 'DEVELOPMENT_STRICT_PASS'
    if scope == 'DEVELOPMENT_STRICT_PASS':
        old=selected['stages'][freeze['guidance']]
        cache=dev_dir/'tasks'/selected['id']/'public_hint.json'
        task_file=Path(selected['public_file'])
        plan.update(public_hint_receipt=dict(path=str(cache),sha256=digest(cache),strategy='PRIMARY'),detailed_diagnostics=False)

        def run_again():
            return run_budgeted_case(run_folder,task_file,'GUIDED_DIFFUSION',plan,backend,freeze['head_sha256'])
    else:
        old=selected['arms']['B5']

        def run_again():
            result=_evaluate_suite_task(work.output,run_folder,selected,{'B5':'GUIDED_DIFFUSION'},plan,backend,
                                        freeze['head_sha256'],policy)
            return result['arms']['B5']
    index=old['selection'] if negative is None else rejection_index
    seed=old['records'][index]['seed']
    plan['budget']['seeds']=[seed]
    stage=run_again()
    if negative is None and stage['selection']!=0:
        raise ValueError('Fresh guarded reproduction of a formal passing task did not pass native validation')
    if negative is not None:
        verified = _reproduction_candidate_receipt(stage, stage['records'][0])
        original = _reproduction_candidate_receipt(old, old['records'][index])
        if (stage['selection'] is not None or verified['status'] != original['status']
                or verified['validation']['gates'] != original['validation']['gates']):
            raise ValueError('Fresh guarded reproduction differs from the formal rejection')
    fresh=Path(stage['run'])/'candidate_000/candidate.npz'
    registered=Path(old['run'])/f'candidate_{index:03d}/candidate.npz'
    with np.load(fresh,allow_pickle=False) as new, np.load(registered,allow_pickle=False) as reference:
        maximum=float(np.max(abs(new['control']-reference['control'])))
        if maximum>1e-10:
            raise ValueError('Fresh identical-noise reproduction diverges from the frozen plan')
    original_stamp=fresh.stat().st_mtime_ns
    repeated=run_again()
    if repeated['run']!=stage['run'] or fresh.stat().st_mtime_ns!=original_stamp:
        raise ValueError('Reproduction restart repeated an already committed planning unit')
    actual=_reproduction_execution(run_folder/'execution', stage, execute_config, backend,
                                   campaign_output=work.output,
                                   config_sha256=execution_manifest['execution_config_sha256'])
    original_execution=None
    if scope=='FORMAL_STRICT_PASS':
        original_execution=next(row['result'] for row in executions
                                if (row['id'],row['method'],row['planning_run'],row['selected'])
                                == (selected['id'],'B5',old['run'],index))
    native_verdict=_reproduction_execution_verdict(original_execution,actual)
    reproduction=report_dir/'reproduction.json'
    _write_frozen(reproduction,dict(scope=scope, task=selected['id'],seed=seed,original_sha256=digest(registered),
                                   original_candidate=str(registered),regenerated_candidate=str(fresh),
                                   regenerated_sha256=digest(fresh),regenerated_planning_run=stage['run'],
                                   maximum_control_difference_rad=maximum,
                                   replay=actual, native_verdict=native_verdict, formal_statistics_reproduced=True,
                                   resume_preserved_mtime=original_stamp,
                                   original_status=old['records'][index]['status'], reproduced_status=stage['records'][0]['status'],
                                   no_b5_evidence_sha256=None if negative is None else digest(negative),
                                   unchanged_historical_assets=historical))
    if native_verdict['original_full_chain_reproduced'] is False:
        raise ValueError(f'The frozen successful native execution and replay chain did not reproduce. See {reproduction}')

    regression,output = _regression_evidence(work, reproduction)
    summary = ('全套回归、正式统计、B5 严格拒绝复现与断点幂等性已核对' if negative is not None
               else '全套回归、正式统计、公开任务原样复现与断点幂等性核对通过')
    return done([regression,reproduction,output], summary)


def _independent_statistics_artifacts(work, records, files):
    report = work.output/'logs/test96_independent_statistics.json'
    if records.get('T53', {}).get('status') != 'DONE' or not report.is_file():
        return None
    proof = read_json(report)
    if (proof.get('schema') != 'ffgd_v2_test96_independent_recomputation_v1' or proof.get('status') != 'VERIFIED'
            or (proof['tasks'], proof['method_task_groups'], proof['candidate_requests']) != (96,576,1728)):
        raise ValueError(f'Independent statistics receipt lacks the formal Test96 denominator: {report}')

    test = work.output/'benchmarks/test96'
    comparison, audit, analysis = (test/f'{name}.json' for name in ('comparison','audit','analysis'))
    script = report.with_name('recompute_test96_statistics.py')
    committed = (('T46', work.output/'ablations/freeze_manifest.json'),
                 ('T50', test/'frozen/manifest.json'), ('T50', test/'frozen/protocol.json'),
                 ('T51', comparison), ('T52', audit), ('T53', analysis))
    def relative(path):
        return path.relative_to(work.root).as_posix()
    hashes = proof['files']
    inputs = [path for _,path in committed]+[work.root/'configs/ffgd/v2/test96.json',script]
    if set(hashes) != {relative(path) for path in inputs}:
        raise ValueError(f'Independent statistics receipt lacks the registered inputs: {report}')
    for task,path in committed:
        row = records[task]
        if row['status'] != 'DONE' or not any(Path(item['path']).resolve() == path.resolve()
                                              and item['sha256'] == hashes[relative(path)] for item in row['outputs']):
            raise ValueError(f'Independent statistics receipt does not match {task} evidence: {path}')
    for path in inputs:
        _record_asset(files, path, hashes[relative(path)])
    receipts = proof['task_receipts_sha256']
    task_ids = {case['id'] for case in read_json(comparison)['cases']}
    if set(receipts) != task_ids or len(task_ids) != 96:
        raise ValueError(f'Independent statistics receipt lacks the registered task receipts: {report}')
    for task,expected in receipts.items():
        _record_asset(files, test/'tasks'/task/'verified_task.json', expected)
    return dict(report=str(report),report_sha256=_record_asset(files,report),script=str(script),
                script_sha256=hashes[relative(script)],analysis_sha256=hashes[relative(analysis)],
                command=f'& $ffgdPython {relative(script)}')


def _budget_readback_artifacts(work, records, files):
    report = work.output/'logs/t54_independent_budget_readback.json'
    if records.get('T54', {}).get('status') != 'DONE' or not report.is_file():
        return None
    receipt=read_json(report)
    if (receipt.get('schema')!='ffgd_v2_independent_budget_readback_v1' or receipt.get('scope')!='COMMITTED_T54'
            or receipt['source_candidate_counts']!={'new':480,'reused':384}):
        raise ValueError(f'Budget verification does not cover the complete registered experiment: {report}')
    budget=work.output/'benchmarks/budget'
    source_hashes=receipt['evidence_sha256']
    committed={Path(row['path']).resolve():row['sha256'] for row in records['T54']['outputs']}
    for name in ('comparison','analysis'):
        path=budget/f'{name}.json'
        expected=source_hashes[f'budget_{name}']
        if committed.get(path.resolve())!=expected:
            raise ValueError(f'Budget verification differs from the committed {name}: {report}')
        _record_asset(files,path,expected)
    registry=budget/'manifest.json'
    _record_asset(files,registry,source_hashes['budget_manifest'])
    tasks=read_json(registry)['tasks']
    for cap,rows in receipt['task_receipts_sha256'].items():
        if cap not in ('6','12','24') or len(rows)!=16 or set(rows)!=set(tasks):
            raise ValueError(f'Budget verification has an incomplete task roster: {report}')
        folder=(work.output/'benchmarks/test96/tasks' if cap=='12' else budget/f'updates_{cap}')
        for task,expected in rows.items():
            _record_asset(files,folder/task/'verified_task.json',expected)
    if set(receipt['task_receipts_sha256'])!={'6','12','24'}:
        raise ValueError(f'Budget verification lacks a registered update count: {report}')
    script=work.root/'scripts/ffgd_verify_budget_readback.py'
    script_hash=_record_asset(files,script,receipt['script_sha256'])
    return dict(report=str(report),report_sha256=_record_asset(files,report),script=str(script),
                script_sha256=script_hash,command='& $ffgdPython scripts/ffgd_verify_budget_readback.py')


def index_artifacts(work):
    state_file=work.output/'campaign_state.json'
    state=read_json(state_file)
    directory=work.output/'reports'
    frozen=read_json(work.output/'ablations/freeze_manifest.json')
    indirect = _indirect_artifacts(work, state['work_units'])
    statistics = _independent_statistics_artifacts(work,state['work_units'],indirect)
    budget_readback = _budget_readback_artifacts(work,state['work_units'],indirect)
    assets={}
    for task,row in state['work_units'].items():
        if task in ('T73', 'T74'):
            continue
        if row['status']=='DONE':
            files=row['outputs']
            for asset in files:
                check_digest(asset['path'],asset['sha256'])
            assets[task]=dict(status=row['status'],files=files)
        elif row['attempts']:
            assets[task]=dict(status=row['status'],failure_log=row.get('failure_log'),attempts=len(row['attempts']))
    paper_build=None
    compiled_assets=[]
    paper_guide=''
    if assets.get('T71',{}).get('status')=='DONE':
        build_receipt=_compile_manuscript(work)
        build=read_json(build_receipt)
        paper_build=dict(status=build['status'],receipt=str(build_receipt),receipt_sha256=_record_asset(indirect,build_receipt))
        for path,expected in {**build['inputs_sha256'],**build['artifact_sha256']}.items():
            _record_asset(indirect,path,expected)
        compiled_assets=[build_receipt,*map(Path,build['artifact_sha256'])]
        paper_guide='论文源文件和编译状态见 [构建收据](paper_build/receipt.json)。\n'
        if build['status']=='BUILT':
            paper_build.update(pdf=build['pdf'],pdf_sha256=build['artifact_sha256'][build['pdf']],pages=build['pages'])
            paper_guide='论文为 [已编译 PDF](paper_build/main.pdf)，构建命令与哈希见 [构建收据](paper_build/receipt.json)。\n'
    sources=work.output/'ablations/guidance/source'
    source_manifest={path.relative_to(sources).as_posix():digest(path)
                     for name in ('ffgd','model_test') for path in sorted((sources/name).rglob('*.py'))}
    robot_dependencies={name:_robot_dependency_assets(root)
                        for name,root in (('workspace',work.root),('frozen_planner',sources))}
    for dependency in robot_dependencies.values():
        for path, expected in dependency['asset_sha256'].items():
            _record_asset(indirect,path,expected)
    delivery_sources = _delivery_sources(work.root)
    archive = directory/'delivery_source.zip'
    _archive_delivery_sources(work.root, archive, delivery_sources)
    regression = work.output/'reports/regression.json'
    runtime = read_json(regression)['inputs']['runtime_environment']
    requirements = directory/'runtime_requirements.txt'
    package_pins = ''.join(f'{name}=={release}\n' for name,release in sorted(runtime['packages'].items()))
    if requirements.is_file() and requirements.read_text(encoding='utf-8') != package_pins:
        raise ValueError(f'Delivery package lock differs from the committed regression environment: {requirements}')
    if not requirements.is_file():
        _atomic_text(requirements,package_pins)
    requirements_hash = _record_asset(indirect,requirements)
    manifest=directory/'artifact_manifest.json'
    saved = read_json(manifest) if manifest.is_file() else {}
    # Git status includes mutable campaign documents. Keep the original capture,
    # while checking the actual delivered source bytes on every recovery.
    git_status = saved['worktree'] if saved else git(work.root,'status','--short').splitlines()
    lock_relative=requirements.relative_to(work.root).as_posix()
    entry='& $ffgdPython scripts/ffgd_run_campaign.py --config configs/ffgd/v2/campaign.json'
    statistics_guide = ''
    if statistics:
        statistics_guide = ('正式任务、配对区间与共同成功质量的核验见[独立统计复算收据](../logs/test96_independent_statistics.json)。\n\n'
                            f'~~~powershell\n{statistics["command"]}\n~~~\n\n')
    if budget_readback:
        statistics_guide += ('三档预算的实际调用、记录复用和失败计时见[独立预算核查](../logs/t54_independent_budget_readback.json)。\n\n'
                             f'~~~powershell\n{budget_readback["command"]}\n~~~\n\n')
    guide_text = saved.get('reproduction_guide',
        f'# 可复现实验入口\n\n在 `{work.root}` 中运行。正式收据使用绝对路径，'
        '接续时须保留原目录和完整归档。\n\n'
        f'回归环境使用 {runtime["platform"]} {runtime["architecture"]}、Python {runtime["python"]} '
        f'和 PyTorch {runtime["torch_runtime"]}。安装按 [运行时依赖锁](runtime_requirements.txt) 固定版本。\n\n'
        f'~~~powershell\nuv venv --python {runtime["python"]} .venv-ffgd-v2\n'
        '$ffgdPython = (Resolve-Path .venv-ffgd-v2/Scripts/python.exe).Path\n'
        'Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue\n'
        f'uv pip install --python $ffgdPython --no-deps -r {lock_relative}\n'
        'uv pip check --python $ffgdPython\n'
        f'& $ffgdPython -c "import torch; assert torch.__version__ == \'{runtime["torch_runtime"]}\', torch.__version__"\n'
        f'{entry} --validate-config\n{entry} --resume\n~~~\n\n'
        '哈希与输入位置见 [artifact_manifest.json](artifact_manifest.json)。\n'
        '研发入口及其配置源码保存在 [delivery_source.zip](delivery_source.zip)。\n'
        f'机器人 Python 参数合同（`model_test/`）随源码包交付。工作区 URDF/mesh 保留在 '
        f'`{work.root / "dual_arm_space_robot_2026"}`；正式规划器使用冻结目录 '
        f'`{sources / "dual_arm_space_robot_2026"}`，其 `model_test/` 同样在冻结源码目录内。\n'
        '大型机器人资产未重复打包；请保留这些目录，或迁移时保持 URDF 与 mesh 的相对路径。'
        '逐文件位置和 SHA256 见索引的 `robot_dependencies`；它们同时列入 `indirect_artifact_sha256`。\n'
        '正式统计和一次原样复跑见 [reproduction.json](reproduction.json)。\n'
        +statistics_guide+paper_guide)
    _write_frozen(manifest,dict(head=git(work.root,'rev-parse','HEAD'),worktree=git_status,
                                frozen_source_location=str(sources),frozen_source_hash=frozen['head_sha256'],
                                source_manifest=source_manifest,recorded_tasks=assets,
                                robot_dependencies=robot_dependencies,
                                indirect_artifact_sha256=indirect,
                                delivery_source_manifest=delivery_sources,delivery_source_archive=str(archive),
                                delivery_source_archive_sha256=digest(archive),
                                runtime_environment=runtime,runtime_requirements=str(requirements),
                                runtime_requirements_sha256=requirements_hash,
                                paper_build=paper_build,independent_statistics=statistics,independent_budget_readback=budget_readback,
                                reproduction_guide=guide_text,
                                environment_path=str(work.output/'baseline/environment.json'),
                                private_witness_scope='LOCAL_OFFLINE_CERTIFICATION_ONLY'))
    guide=directory/'reproduction.md'
    if guide.is_file() and guide.read_text(encoding='utf-8') != guide_text:
        raise ValueError(f'Reproduction guide differs from its frozen content: {guide}')
    if not guide.is_file():
        _atomic_text(guide, guide_text)
    return done([manifest,guide,archive,requirements,*compiled_assets],
                '代码快照、依赖锁、冻结配置、数据、模型及所有已提交证据完成索引')


def _application_supplement_assets(output, name, report, records):
    """Bind a newer retry to the immutable T73 delivery it supplements."""
    supplement=report.parent/'delivery_supplement.json'
    if not supplement.is_file():
        return {}
    saved=read_json(supplement)
    task=next(task for task,label in APPLICATION_TASKS if label==name)
    result=read_json(report)
    current=saved.get('current_result',{})
    prior=saved.get('prior_delivery',{})
    if (saved.get('schema')!='ffgd_application_recovery_delivery_v1' or saved.get('application')!=name
            or saved.get('task')!=task or saved.get('application_retry')!=result.get('application_retry')
            or saved.get('publication')!='SUPPLEMENT_TO_COMMITTED_S7'
            or Path(current.get('path','')).resolve()!=report.resolve() or current.get('sha256')!=digest(report)
            or records['T73']['status']!='DONE' or prior.get('T73')!=records['T73'].get('outputs')):
        raise ValueError(f'Application recovery supplement differs from the committed delivery: {supplement}')
    for entries in prior.values():
        for asset in entries:
            check_digest(asset['path'],asset['sha256'])
    assets=saved['artifact_sha256']
    if assets.get(str(report.resolve()))!=current['sha256']:
        raise ValueError(f'Application recovery supplement omits its current result: {supplement}')
    for path,expected in assets.items():
        check_digest(path,expected)
    return assets


def close_campaign(work):
    from .campaign import BlockedWork

    state=read_json(work.output/'campaign_state.json')
    records=state['work_units']
    unverified=[task for task in TASKS if task!='T74' and records[task]['status']!='DONE']
    directory=work.output/'reports'
    formal=read_json(work.output/'benchmarks/test96/analysis.json')
    replay=read_json(work.output/'executions/test96/replay_report.json')
    passes=formal['methods']['B5']
    lines=['# FFGD-V2 结项报告','','Test96 共登记 1,728 条请求。','',
           '| 登记指标 | 通过或命中 | 实测比例 | 研究目标 |','|---|---:|---:|---:|']
    missing_statistics=[]
    targets=formal.get('research_targets',{})
    for key,label in (('bare_approximate_pose_rate','裸扩散近似末端位姿'),
                      ('strict_candidate_rate','去噪内引导候选严格通过'),
                      ('task_any_strict_rate','去噪内引导任务至少一条通过'),
                      ('nonstraight_candidate_rate','去噪内引导非直达候选严格通过')):
        row=targets.get(key)
        if row is None:
            missing_statistics.append(key)
            lines.append(f'| {label} | 待核验 | 待核验 | 待核验 |')
            continue
        lines.append(f"| {label} | {row['hits']}/{row['count']} | {100*row['observed']:.1f}% | {100*row['target']:g}% |")
    lines.extend(['','| 主比较 | 通过率差（百分点） | 95% 区间 | Holm 校正 p | 操作性判据 | 完整配对裁决任务 |',
                  '|---|---:|---:|---:|---|---:|'])
    effects=formal.get('primary_paired_contrasts',{})
    paired_coverage=formal.get('observation_coverage',{}).get('primary_contrasts',{})
    for key in ('B4_minus_B2','B5_minus_B4'):
        row=effects.get(key)
        paired=paired_coverage.get(key)
        label=key.replace('_minus_','−')
        if row is None or paired is None:
            missing_statistics.append(key)
        paired_count=f"{paired['full_physical_pair_tasks']}/{paired['task_pairs_requested']}" if paired else '待核验'
        if row is None:
            lines.append(f'| {label} | 待核验 | 待核验 | 待核验 | 待核验 | {paired_count} |')
            continue
        low,high=row['ci95']
        criterion='达到' if row['meets_joint_advantage_criterion'] else '未达到'
        lines.append(f"| {label} | {100*row['difference']:+.2f} | "
                     f"[{100*low:+.2f}, {100*high:+.2f}] | {row['holm_p_value']:.4g} | {criterion} | "
                     f"{paired_count} |")
    lines.extend(['','主比较以登记请求为分母。独立裁决覆盖和运行预算见 [Test96 审计](../benchmarks/test96/audit.json)。'
                  '规划可行性采用自适应原生数值验收。','',
                  f"正式评测共尝试 {replay['requested']} 条入选轨迹的原生执行，见 [执行与重放判定](../executions/test96/replay_report.json)。",'',
                  '| 应用 | 任务状态 | 规划 | 执行 | 重放 |','|---|---|---|---|---|'])
    application_reports={}
    for task, name in APPLICATION_TASKS:
        reports=_application_reports(work.output,name,records[task])
        artifact=reports[-1] if reports else None
        application_reports[task]=artifact
        status=records[task]['status']
        if artifact is not None:
            relative=artifact.relative_to(work.output).as_posix()
            outcome=read_json(artifact)['native_outcomes']
            lines.append(f"| [{name}](../{relative}) | {status} | {outcome['plan_status']} | "
                         f"{outcome['execution_status']} | {outcome['replay_status']} |")
        else:
            lines.append(f'| {name} | {status} | 工件待核验 | 工件待核验 | 工件待核验 |')
    blocked=[task for task in unverified if records[task]['status']=='BLOCKED']
    pending=[task for task in unverified if task not in blocked]
    application_names = dict(APPLICATION_TASKS)
    unsupported_blocks = [task for task in blocked if task not in application_names]
    block_errors = [f"T53 缺少登记统计或裁决覆盖 {'、'.join(missing_statistics)}"] if missing_statistics else []
    index_file = directory/'artifact_manifest.json'
    index_data=read_json(index_file) if index_file.is_file() else {}
    indexed=index_data.get('indirect_artifact_sha256',{})
    paper_build=index_data.get('paper_build')
    if paper_build:
        check_digest(paper_build['receipt'],paper_build['receipt_sha256'])
        if paper_build['status']=='BUILT':
            check_digest(paper_build['pdf'],paper_build['pdf_sha256'])
            lines.extend(['',f"论文已编译为 [{paper_build['pages']} 页 PDF](paper_build/main.pdf)。"])
        else:
            lines.extend(['','论文源文件已归档，PDF 构建状态见 [构建收据](paper_build/receipt.json)。'])
    smoke = work.output/'ablations/e2e_smoke/manifest.json'
    formal_negative = False
    no_pass = smoke.with_name('formal_no_b5_strict_pass.json')
    if 'T46' in unsupported_blocks and no_pass.is_file():
        negative, evidence = _formal_no_b5_evidence(work.output)
        reproduction = directory/'reproduction.json'
        no_b5 = read_json(reproduction) if reproduction.is_file() else {}
        failure_log = records['T46'].get('failure_log')
        if (smoke.is_file() or passes['candidate_passes'] != 0 or passes['tasks_passed'] != 0
                or not failure_log or not Path(failure_log).is_file()
                or indexed.get(str(negative.resolve())) != digest(negative)
                or no_b5.get('scope') != 'FORMAL_NEGATIVE_RESULT'
                or no_b5.get('no_b5_evidence_sha256') != digest(negative)
                or no_b5.get('original_status') != 'REJECTED' or no_b5.get('reproduced_status') != 'REJECTED'):
            block_errors.append('T46: the documented formal negative or its independent reproduction is incomplete')
        else:
            formal_negative = True
            unsupported_blocks.remove('T46')
            lines.extend(('', '正式对照和拒绝复现证据已归档。去噪内规划的严格成功案例仍缺失，核心规划闭环尚未建立。',
                          f"本次对照中出现严格通过的方式为 {', '.join(evidence['methods_with_strict_success']) or '无'}。",
                          '见 [正式无 B5 成功记录](../ablations/e2e_smoke/formal_no_b5_strict_pass.json)。'))
            measured = evidence.get('observation_coverage', {}).get('methods', {}).get('B5')
            if measured is not None:
                lines.append(f"去噪内方法有 {measured['strict_verdict_candidates']}/{measured['candidate_requests']} 个请求"
                             "得到独立物理判定，物理负结果适用于这些已判定的请求。")
    for task in blocked:
        if task not in application_names:
            continue
        record = records[task]
        artifact = application_reports[task]
        log = record.get('failure_log')
        if not record.get('summary') or not log or not Path(log).is_file() or artifact is None:
            block_errors.append(f'{task}: missing original reason, failure log or application report')
            continue
        result = read_json(artifact)
        evidence = result.get('trajectory_evidence', {})
        original_hash=indexed.get(str(artifact.resolve()))
        if original_hash!=digest(artifact):
            supplemental=_application_supplement_assets(work.output,application_names[task],artifact,records)
            original_hash=supplemental.get(str(artifact.resolve()))
        if (original_hash != digest(artifact)
                or not evidence.get('resource_block_before_trajectory') or evidence.get('complete')
                or result.get('native_outcomes', {}).get('plan_status') != 'BLOCKED_BEFORE_TRAJECTORY'):
            block_errors.append(f'{task}: application block lacks its indexed S6 evidence')
    lines.append('')
    for task in blocked:
        reason=' '.join(records[task]['summary'].split())
        lines.append(f'- **{task} 受阻。** {reason}')
    if blocked:
        lines.append('')
    if pending:
        lines.append(f"仍待核验的任务为 {', '.join(pending)}。")
    elif not blocked:
        lines.append('登记任务的实测判定和证据均已核验。')
    elif not formal_negative:
        lines.append('应用阻塞保留为未完成范围；T74 报告核验完成不代表整轮目标完成。')
    if formal_negative and any(task in application_names for task in blocked):
        lines.append('应用阻塞保留为未完成范围。')
    if unsupported_blocks or block_errors:
        lines.append(f'结项尚缺有效证据：{unsupported_blocks + block_errors}。')
    needs_handoff = bool(blocked) and not getattr(work, 'supports_partial_finalization', False)
    if needs_handoff:
        lines.append('当前 runner 尚不支持带应用阻塞的结项状态同步；报告已生成，T74 尚未提交。')
    lines.extend((
                  '正式研究结论见 [Test96 报告](test96.md)。运行输入与恢复入口见 [复现说明](reproduction.md)。',''))
    report=directory/'final_report.md'
    _atomic_text(report,'\n'.join(lines))
    if pending or unsupported_blocks or block_errors or not (formal_negative or smoke.is_file()):
        raise ValueError(f'Final research contract has pending evidence: {report}')
    if needs_handoff:
        command = (f'& "{sys.executable}" scripts/ffgd_run_campaign.py --config "{work.config_file}" '
                   '--resume --wait-for-active')
        raise BlockedWork(f'T74 核验报告已生成，需在当前 runner 交回锁后使用更新入口提交真实完成计数。'
                          f'未完成事项保持原状态。恢复命令：{command}。证据：{report}')
    summary = ('核心研究、主评测执行和结项报告已核验；应用阻塞保留，整轮未完成' if blocked
               else '正式比较、原生执行、应用、论文证据及复现入口完成最终核验')
    if formal_negative:
        return done([report], '正式对照、拒绝复现和结项报告已核验，核心规划成功门仍未达成',
                    core_delivery_complete=False, execution_evaluation_complete=True, formal_negative=True,
                    blocked_applications=[task for task in blocked if task in application_names],
                    all_registered_tasks_complete=False)
    return done([report], summary, core_delivery_complete=True, execution_evaluation_complete=True,
                blocked_applications=blocked, all_registered_tasks_complete=not blocked)


def write_application_recovery_supplement(work, name, attempt_dir):
    """Index a recovery published after S7 without rewriting the committed delivery."""
    retry = getattr(work, 'application_retry', 0)
    if retry == 0:
        return None
    records = read_json(work.output/'campaign_state.json')['work_units']
    if records['T73']['status'] != 'DONE':
        return None
    registered = records[work.task]
    expected = work.output/'executions/applications'/name/'retries'/f'retry_{retry:03d}'
    if (dict(APPLICATION_TASKS).get(work.task) != name
            or registered.get('application_retry') != retry
            or attempt_dir.resolve() != expected.resolve()):
        raise ValueError(f'Application delivery supplement differs from its registered recovery: {attempt_dir}')

    files = {}
    reports = _application_artifacts(work.output, name, files, record=registered)
    report = expected/'result.json'
    if not reports or reports[-1].resolve() != report.resolve():
        raise ValueError(f'Application recovery is missing its latest verified result: {report}')

    previous_delivery = {}
    for task in ('T73', 'T74'):
        if records[task]['status'] == 'DONE':
            assets = records[task]['outputs']
            for entry in assets:
                check_digest(entry['path'], entry['sha256'])
            previous_delivery[task] = assets
    result = read_json(report)
    outcome = result['native_outcomes']
    supplement = attempt_dir/'delivery_supplement.json'
    _write_frozen(supplement, dict(
        schema='ffgd_application_recovery_delivery_v1',
        application=name, task=work.task, application_retry=retry,
        publication='SUPPLEMENT_TO_COMMITTED_S7',
        prior_delivery=previous_delivery, recorded_attempts=[str(path.resolve()) for path in reports],
        current_result=dict(path=str(report.resolve()), sha256=files[str(report.resolve())]),
        native_outcomes={field:outcome[field] for field in ('plan_status','execution_status','replay_status')},
        recovery_still_blocked=result['trajectory_evidence']['resource_block_before_trajectory'],
        artifact_sha256=files))
    return supplement
