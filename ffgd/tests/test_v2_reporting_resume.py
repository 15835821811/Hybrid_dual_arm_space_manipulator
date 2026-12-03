"""Software checks for interruption between final evidence and task commit."""
import os
from pathlib import Path
from hashlib import sha256
from types import SimpleNamespace
import zipfile

import pytest

from ffgd.orchestration import atomic_json
from ffgd.v2 import spec_reporting as reporting
from ffgd.v2.history import digest, read_json


@pytest.fixture
def work(tmp_path):
    root = tmp_path/'checkout'
    output = root/'artifacts/ffgd/v2'
    logs = output/'logs/T72/attempt_001'
    logs.mkdir(parents=True)
    (output/'reports').mkdir()
    (root/'ffgd').mkdir()
    (root/'scripts').mkdir()
    (root/'ffgd/core.py').write_text('value = 1\n', encoding='utf-8')
    (root/'scripts/ffgd_run_campaign.py').write_text('value = 2\n', encoding='utf-8')
    atomic_json(root/'configs/ffgd/v2/campaign.json', dict(scope='SOFTWARE_FIXTURE'))
    return SimpleNamespace(root=root, output=output, log_dir=logs)


def test_figure_resume_preserves_verified_pdf(work, monkeypatch):
    import ffgd_v2_paper
    import ffgd_v2_plot_hint16

    output = work.output/'figures'
    output.mkdir()
    hint_pdf = output/'ffgd_v2_hint16.pdf'
    hint_pdf.write_bytes(b'%PDF software fixture')
    receipt = hint_pdf.with_suffix('.json')
    atomic_json(receipt, dict(figure_sha256=digest(hint_pdf)))
    inputs = reporting._report_paths(work)
    for path in inputs:
        atomic_json(path, dict(scope='SOFTWARE_FIXTURE'))
    trace = output/'example_trace.npz'
    trace.write_bytes(b'software trace')
    report = work.output/'reports/figure_audit.json'
    atomic_json(report, dict(inputs_sha256={str(path): digest(path) for path in (*inputs, receipt)},
                             figure_sha256={str(hint_pdf): digest(hint_pdf)},
                             representative=dict(source_artifacts_sha256={str(trace):digest(trace)})))
    monkeypatch.setattr(ffgd_v2_plot_hint16, 'render_hint16', lambda *_: (hint_pdf, receipt))
    monkeypatch.setattr(ffgd_v2_paper, '_make_figures', lambda *_: pytest.fail('Rebuilt a committed figure'))

    original_mtime = hint_pdf.stat().st_mtime_ns
    assert reporting.make_figures(work)['outputs'] == (report, hint_pdf, receipt)
    assert hint_pdf.stat().st_mtime_ns == original_mtime
    trace.write_bytes(b'changed software trace')
    with pytest.raises(ValueError, match='Digest mismatch'):
        reporting.make_figures(work)
    trace.write_bytes(b'software trace')
    hint_pdf.write_bytes(b'%PDF changed fixture')
    with pytest.raises(ValueError, match='Digest mismatch'):
        reporting.make_figures(work)


@pytest.mark.parametrize('allow_full', [False, True])
def test_representative_uses_observed_native_record_with_its_own_method(work, monkeypatch, allow_full):
    import ffgd_v2_render

    request = work.output/'request'
    problem = request/'problem.json'
    atomic_json(problem, dict(initial=dict(snapshot_file='initial.npz')))
    initial = request/'initial.npz'
    initial.write_bytes(b'snapshot fixture')
    attempts = [dict(id='no-input',method='B5',result=dict(recorded_trace='execution.npz',execution_steps=0))]
    for name, trace in [('B5','execution_partial.npz'), ('B2','execution.npz')]:
        if name == 'B2' and not allow_full:
            continue
        run = work.output/name
        atomic_json(run/'provenance.json', dict(planning_directory=str(request)))
        (run/trace).write_bytes(b'native trace fixture')
        attempts.append(dict(id=name+'-task', method=name, result=dict(
            execution_run=str(run), recorded_trace=trace, execution_sha256=digest(run/trace), execution_status='EXECUTION_FAILED',
            replay_status='REPLAY_PARTIAL_MATCH' if name == 'B5' else 'REPLAY_VALID',execution_steps=3)))
    calls = []
    def render(source, target, *, recorded_trace):
        calls.append((source, recorded_trace))
        return [target/'native_metrics.pdf']

    monkeypatch.setattr(ffgd_v2_render, 'render_saved_execution', render)
    figures, report = reporting._representative_figures(work.output, [], attempts)
    expected = attempts[-1]
    source = Path(expected['result']['execution_run'])
    trace = expected['result']['recorded_trace']
    assert calls == [(source, trace)] and figures == [work.output/'figures/example/native_metrics.pdf']
    assert (report['method'], report['task'], report['trace']) == (expected['method'], expected['id'], trace)
    assert report['source_artifacts_sha256'] == {str(p):digest(p) for p in (source/trace, source/'provenance.json', problem, initial)}
    (source/trace).write_bytes(b'changed trace fixture')
    with pytest.raises(ValueError, match='Digest mismatch'):
        reporting._representative_figures(work.output, [], attempts)
    assert calls == [(source, trace)]


def test_native_media_receipt_tracks_the_recorded_prefix_and_detects_changed_output(work):
    from ffgd_v2_render import check_recorded_render

    trace=work.output/'execution.npz'
    trace.write_bytes(b'short recorded software trace')
    figure=work.output/'world_motion.pdf'
    figure.write_bytes(b'%PDF software figure')
    receipt=work.output/'recorded_render.json'
    atomic_json(receipt,dict(schema='ffgd_v2_recorded_render_v1',recorded_trace=trace.name,recorded_steps=8,
                             planned_steps=16000,partial_horizon=True,inputs_sha256={str(trace):digest(trace)},
                             outputs_sha256={str(figure):digest(figure)}))
    context=dict(execution_run=str(trace.parent),recorded_trace=trace.name,execution_steps=8,
                 planned_steps=16000,execution_sha256=digest(trace))
    check_recorded_render([figure,receipt],context)
    with pytest.raises(ValueError,match='differs from the registered trace'):
        check_recorded_render([figure,receipt],dict(context,execution_steps=16000))
    figure.write_bytes(b'%PDF changed software figure')
    with pytest.raises(ValueError,match='Digest mismatch'):
        check_recorded_render([figure,receipt],context)


def test_representative_skips_run_without_saved_trajectory(work, monkeypatch):
    run = work.output/'first_run'
    run.mkdir()
    saved = work.output/'second_run/candidate_002/candidate.npz'
    atomic_json(saved.with_name('candidate.json'), dict(status='REJECTED'))
    saved.write_bytes(b'trajectory fixture')
    task = Path('task_1/problem.json')
    problem = work.output/'benchmarks/test96/frozen'/task
    atomic_json(problem, {})
    cases = [dict(id=key, path=str(task), sha256=digest(problem), arms=dict(B5=dict(run=str(directory), selection=None)))
             for key, directory in [('empty',run), ('recorded',saved.parent.parent)]]
    def render(stage, received_problem, target, *, candidate_file):
        assert stage == cases[1]['arms']['B5'] and received_problem == problem and candidate_file == saved
        return [target/'planned_joint_motion.pdf']

    monkeypatch.setattr(reporting, '_plot_saved_candidate', render)
    figures, report = reporting._representative_figures(work.output, cases, [])
    assert figures == [work.output/'figures/example/planned_joint_motion.pdf']
    assert (report['task'], report['method'], report['candidate_status'], report['trace']) == ('recorded','B5','REJECTED',None)
    assert report['source_artifacts_sha256'][str(saved)] == digest(saved)


def test_artifact_index_resolves_request_paths_from_t42_tasks(work, monkeypatch):
    guidance = work.output/'ablations/guidance'
    stage = dict(run='original_run')
    atomic_json(guidance/'comparison.json', dict(cases=[dict(id='case-01', stages={'G2':stage})]))
    requests = []

    def collect(details, files, *, request_folder, campaign_output):
        requests.append((details, request_folder, campaign_output))

    monkeypatch.setattr(reporting, '_planning_artifacts', collect)
    reporting._indirect_artifacts(work, {'T42': {'status':'DONE'}})
    assert requests == [(stage, guidance/'tasks/case-01/G2', work.output)]


def test_regression_resume_reuses_completed_log_and_checks_current_inputs(work, monkeypatch):
    reproduction = work.output/'reports/reproduction.json'
    atomic_json(reproduction, dict(scope='SOFTWARE_FIXTURE'))
    calls = []

    def run(*args, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(returncode=0, stdout='14 passed in 2.0s\n', stderr='')

    monkeypatch.setenv('PYTHONPATH','software-overlay')
    monkeypatch.setattr(reporting.subprocess, 'run', run)
    report, log = reporting._regression_evidence(work, reproduction)
    assert read_json(report)['inputs']['runtime_environment'] == reporting._regression_environment()
    assert calls[0]['env']['PYTHONPATH'].split(os.pathsep)==[str((work.root/'scripts').resolve()),'software-overlay']
    stamps = report.stat().st_mtime_ns, log.stat().st_mtime_ns
    work.log_dir = work.output/'logs/T72/attempt_002'
    work.log_dir.mkdir()
    assert reporting._regression_evidence(work, reproduction) == (report, log)
    assert len(calls) == 1
    assert stamps == (report.stat().st_mtime_ns, log.stat().st_mtime_ns)
    original_log = log.read_text(encoding='utf-8')
    log.write_text('changed evidence', encoding='utf-8')
    with pytest.raises(ValueError, match='Digest mismatch'):
        reporting._regression_evidence(work, reproduction)
    log.write_text(original_log, encoding='utf-8')
    (work.root/'ffgd/core.py').write_text('value = 3\n', encoding='utf-8')
    with pytest.raises(ValueError, match='differs from current inputs'):
        reporting._regression_evidence(work, reproduction)
    assert len(calls) == 1


def test_index_resume_after_manifest_commit_preserves_source_and_attempt_identity(work, monkeypatch):
    monkeypatch.setattr(reporting, '_indirect_artifacts', lambda _work, _records: {})
    frozen_source = work.output/'ablations/guidance/source/ffgd'
    frozen_source.mkdir(parents=True)
    (frozen_source/'core.py').write_text('value = 1\n', encoding='utf-8')
    for root in (work.root,frozen_source.parent):
        model=root/'model_test'
        model.mkdir()
        (model/'robot_model_spec_v5.py').write_text('scope = "SOFTWARE_FIXTURE"\n',encoding='utf-8')
        urdf=root/'dual_arm_space_robot_2026/urdf/dual_arm_space_robot_2026.urdf'
        urdf.parent.mkdir(parents=True)
        urdf.write_text('<robot name="software_fixture"/>',encoding='utf-8')
    atomic_json(work.output/'ablations/freeze_manifest.json', dict(head_sha256='frozen-source'))
    evidence = work.output/'reports/regression.json'
    runtime = dict(python='3.10.19',platform='win32',architecture='AMD64',torch_runtime='2.6.0+cpu',
                   packages={'torch':'2.6.0','numpy':'1.26.4','matplotlib':'3.9.4'})
    atomic_json(evidence, dict(scope='SOFTWARE_FIXTURE',inputs=dict(runtime_environment=runtime)))
    (work.root/'requirements-ffgd.lock').write_text('numpy==1.26.4\n',encoding='utf-8')
    manuscript=work.output/'reports/manuscript_evidence.json'
    atomic_json(manuscript,dict(scope='SOFTWARE_ONLY_BUILD'))
    compiled=work.output/'reports/paper_build/receipt.json'
    compiled.parent.mkdir()
    pdf=compiled.parent/'main.pdf'
    pdf.write_bytes(b'%PDF SOFTWARE_FIXTURE')
    atomic_json(compiled,dict(status='BUILT',pdf=str(pdf),pages=1,inputs_sha256={str(manuscript):digest(manuscript)},
                              artifact_sha256={str(pdf):digest(pdf)}))
    monkeypatch.setattr(reporting,'_compile_manuscript',lambda _:compiled)
    state = dict(work_units={
        'T71': dict(status='DONE', attempts=[{}], outputs=[dict(path=str(manuscript), sha256=digest(manuscript))]),
        'T72': dict(status='DONE', attempts=[{}], outputs=[dict(path=str(evidence), sha256=digest(evidence))]),
        'T73': dict(status='RUNNING', attempts=[{}]),
        'T74': dict(status='NOT_STARTED', attempts=[]),
    })
    state_file = work.output/'campaign_state.json'
    atomic_json(state_file, state)
    monkeypatch.setattr(reporting, 'git', lambda _root, *args: 'head' if args[0]=='rev-parse' else ' M status.md')
    original_write = reporting._atomic_text

    def interrupted_write(path, contents):
        if path.name=='reproduction.md':
            raise RuntimeError('simulated interruption before guide write')
        original_write(path, contents)

    monkeypatch.setattr(reporting, '_atomic_text', interrupted_write)
    with pytest.raises(RuntimeError, match='simulated interruption'):
        reporting.index_artifacts(work)
    manifest = work.output/'reports/artifact_manifest.json'
    archive = work.output/'reports/delivery_source.zip'
    lock = work.output/'reports/runtime_requirements.txt'
    committed = (manifest,archive,lock)
    original_hashes = tuple(digest(path) for path in committed)
    original_stamps = tuple(path.stat().st_mtime_ns for path in committed)
    state['work_units']['T73']['attempts'].append({})
    atomic_json(state_file, state)
    monkeypatch.setattr(reporting, 'git', lambda _root, *args: 'head' if args[0]=='rev-parse' else ' M status.md\n M todo.md')
    monkeypatch.setattr(reporting, '_atomic_text', original_write)
    result = reporting.index_artifacts(work)
    assert set(result['outputs']) == {path.resolve() for path in (*committed,manifest.parent/'reproduction.md',compiled,pdf)}
    assert original_hashes == tuple(digest(path) for path in committed)
    assert original_stamps == tuple(path.stat().st_mtime_ns for path in committed)
    saved = read_json(manifest)
    assert set(saved['recorded_tasks']) == {'T71','T72'}
    assert (manifest.parent/'reproduction.md').read_text(encoding='utf-8') == saved['reproduction_guide']
    assert saved['runtime_environment']==runtime and saved['runtime_requirements_sha256']==digest(lock)
    assert saved['indirect_artifact_sha256'][str(lock.resolve())]==digest(lock)
    assert lock.read_text(encoding='utf-8')=='matplotlib==3.9.4\nnumpy==1.26.4\ntorch==2.6.0\n'
    assert 'uv pip check' in saved['reproduction_guide']
    assert '[已编译 PDF](paper_build/main.pdf)' in saved['reproduction_guide']
    assert saved['paper_build']['pdf_sha256']==digest(pdf)
    assert saved['indirect_artifact_sha256'][str(compiled)]==digest(compiled)
    with zipfile.ZipFile(archive) as bundle:
        assert 'scripts/ffgd_run_campaign.py' in bundle.namelist()
        assert 'configs/ffgd/v2/campaign.json' in bundle.namelist()
        assert 'model_test/robot_model_spec_v5.py' in bundle.namelist()
        assert 'requirements-ffgd.lock' in bundle.namelist()
        assert not any(name.endswith('.urdf') for name in bundle.namelist())
    assert 'model_test/robot_model_spec_v5.py' in saved['source_manifest']
    assert set(saved['robot_dependencies'])=={'workspace','frozen_planner'}
    for dependency in saved['robot_dependencies'].values():
        for path,expected in dependency['asset_sha256'].items():
            assert saved['indirect_artifact_sha256'][path]==expected==digest(path)
    frozen_urdf=frozen_source.parent/'dual_arm_space_robot_2026/urdf/dual_arm_space_robot_2026.urdf'
    original_urdf=frozen_urdf.read_bytes()
    frozen_urdf.write_bytes(b'<robot name="changed_software_fixture"/>')
    with pytest.raises(ValueError,match='Existing input receipt differs'):
        reporting.index_artifacts(work)
    assert original_hashes==tuple(digest(path) for path in committed)
    frozen_urdf.write_bytes(original_urdf)
    lock_content = lock.read_bytes()
    lock.write_text('torch==2.6.1\n',encoding='utf-8')
    with pytest.raises(ValueError,match='package lock differs'):
        reporting.index_artifacts(work)
    lock.write_bytes(lock_content)
    (work.root/'scripts/ffgd_run_campaign.py').write_text('value = 99\n', encoding='utf-8')
    with pytest.raises(ValueError, match='archive differs'):
        reporting.index_artifacts(work)


def test_statistics_index_binds_script_and_each_registered_task_receipt(work):
    suite = work.output/'benchmarks/test96'
    cases = [dict(id=f'software_{index:03d}') for index in range(96)]
    records, files = {}, {}
    for task,path in (('T46',work.output/'ablations/freeze_manifest.json'),
                      ('T50',suite/'frozen/manifest.json'), ('T50',suite/'frozen/protocol.json'),
                      ('T51',suite/'comparison.json'), ('T52',suite/'audit.json'), ('T53',suite/'analysis.json')):
        payload = dict(cases=cases) if task == 'T51' else dict(scope='SOFTWARE_FIXTURE')
        atomic_json(path,payload)
        value = digest(path)
        records.setdefault(task,dict(status='DONE',outputs=[]))['outputs'].append(dict(path=str(path),sha256=value))
        files[path.relative_to(work.root).as_posix()] = value
    config = work.root/'configs/ffgd/v2/test96.json'
    atomic_json(config,dict(scope='SOFTWARE_FIXTURE'))
    script = work.output/'logs/recompute_test96_statistics.py'
    script.write_text('scope = "SOFTWARE_FIXTURE"\n',encoding='utf-8')
    for path in (config,script):
        files[path.relative_to(work.root).as_posix()] = digest(path)
    per_task = {}
    for case in cases:
        receipt = suite/'tasks'/case['id']/'verified_task.json'
        atomic_json(receipt,case)
        per_task[case['id']] = digest(receipt)
    report = script.with_name('test96_independent_statistics.json')
    atomic_json(report,dict(schema='ffgd_v2_test96_independent_recomputation_v1',status='VERIFIED',
                           tasks=96,method_task_groups=576,candidate_requests=1728,files=files,task_receipts_sha256=per_task))
    index = {}
    saved = reporting._independent_statistics_artifacts(work,records,index)
    assert saved['report_sha256'] == index[str(report)] == digest(report)
    assert saved['command'] == '& $ffgdPython artifacts/ffgd/v2/logs/recompute_test96_statistics.py'
    assert reporting._delivery_sources(work.root)[script.relative_to(work.root).as_posix()] == digest(script)
    assert index[str(receipt)] == digest(receipt)
    atomic_json(receipt,dict(scope='CHANGED_SOFTWARE_TASK'))
    with pytest.raises(ValueError,match='Indirect artifact hash mismatch'):
        reporting._independent_statistics_artifacts(work,records,{})


def test_training_index_checks_checkpoint_config_and_log_bytes(work):
    directory = work.output/'checkpoints/main'
    directory.mkdir(parents=True)
    dataset = work.output/'datasets/dataset'
    dataset.mkdir(parents=True)
    (dataset/'prior.npz').write_bytes(b'software dataset')
    atomic_json(dataset/'dataset_manifest.json', dict(data_hash=digest(dataset/'prior.npz')))
    atomic_json(directory/'locked_training.json', dict(dataset=str(dataset)))
    for name in ('best.pt', 'last.pt'):
        (directory/name).write_bytes(name.encode('utf-8'))
        atomic_json((directory/name).with_suffix('.identity.json'), dict(sha256=digest(directory/name)))
    log = directory/'validation.jsonl'
    log.write_text('{"scope":"SOFTWARE_FIXTURE"}\n', encoding='utf-8')
    receipt = directory/'receipt.json'
    atomic_json(receipt, dict(checkpoint=str(directory/'best.pt'), checkpoint_hash=digest(directory/'best.pt'),
                             latest_checkpoint=str(directory/'last.pt'), latest_checkpoint_hash=digest(directory/'last.pt'),
                             training_config_sha256=digest(directory/'locked_training.json'),
                             dataset_hash=digest(dataset/'prior.npz'), log_hashes={str(log):digest(log)}))
    files = {}
    reporting._training_artifacts(receipt, files)
    assert str(log.resolve()) in files and str((directory/'last.pt').resolve()) in files
    log.write_text('changed log', encoding='utf-8')
    with pytest.raises(ValueError, match='Indirect artifact hash mismatch'):
        reporting._training_artifacts(receipt, {})


def test_dataset_index_keeps_subset_labels_and_checks_shard_hash(work):
    full, subset = work.output/'full', work.output/'subset'
    full.mkdir()
    subset.mkdir()
    (full/'prior.npz').write_bytes(b'full software labels')
    (subset/'prior.npz').write_bytes(b'subset software labels')
    original = full/'dataset_manifest.json'
    atomic_json(original, dict(data_hash=digest(full/'prior.npz')))
    shard = full/'chunk_000.npz'
    shard.write_bytes(b'software shard')
    manifest = subset/'dataset_manifest.json'
    atomic_json(manifest, dict(dataset_path=str(subset), data_hash=digest(subset/'prior.npz'),
                              training_manifest=str(original), training_manifest_sha256=digest(original),
                              shard_root=str(full), chunks=[dict(path=shard.name, dataset_sha256=digest(shard))]))
    files = {}
    reporting._dataset_artifacts(manifest, files)
    assert str((subset/'prior.npz').resolve()) in files
    assert str((full/'prior.npz').resolve()) not in files
    shard.write_bytes(b'changed shard')
    with pytest.raises(ValueError, match='Indirect artifact hash mismatch'):
        reporting._dataset_artifacts(manifest, {})


def _loader_resume_fixture(work, *, interrupted_exit_observed=True):
    folder = work.output/'datasets/loader_checks/shard_resume'
    atomic_json(folder/'inputs.json', dict(paths=['software_family_0', 'software_family_1']))
    for index in (0, 1):
        shard = folder/f'chunk_{index:03d}.npz'
        shard.write_bytes(f'software probe shard {index}'.encode('utf-8'))
        atomic_json(shard.with_suffix('.json'), dict(path=shard.name, dataset_sha256=digest(shard),
                    families=[f'family_{index}'], family_receipts_sha256=[str(index)], retained_modes=1))
    first = folder/'chunk_000.npz'
    checkpoint = folder/'interruption_checkpoint.json'
    atomic_json(checkpoint, dict(requested_exit=91, shard_sha256=digest(first),
                                shard_mtime_ns=first.stat().st_mtime_ns, state='COMMITTED_BEFORE_FORCED_EXIT'))
    if interrupted_exit_observed:
        atomic_json(folder/'interrupted_process.json', dict(exit_code=91, stderr=''))
    atomic_json(folder/'resumed_process.json', dict(exit_code=0, stderr=''))
    report = work.output/'datasets/loader_test.json'
    atomic_json(report, dict(restored_fixture=str(folder), interruption_checkpoint_sha256=digest(checkpoint),
                            unchanged_shard_sha256=digest(first), unchanged_shard_mtime_ns=first.stat().st_mtime_ns,
                            interrupted_exit=91 if interrupted_exit_observed else None,
                            interrupted_exit_observed=interrupted_exit_observed, resumed_exit=0))
    return report, folder


def test_loader_resume_index_keeps_original_shards_and_exit_evidence_without_rebuilding(work):
    report, folder = _loader_resume_fixture(work)
    expected = [report, *(folder/name for name in ('inputs.json', 'interruption_checkpoint.json',
                'interrupted_process.json', 'resumed_process.json', 'chunk_000.json', 'chunk_001.json',
                'chunk_000.npz', 'chunk_001.npz'))]
    stamps = {str(path.resolve()): (digest(path), path.stat().st_mtime_ns) for path in expected}
    records = {'T26': dict(status='DONE')}
    for _ in range(2):
        assert reporting._indirect_artifacts(work, records) == {path:value[0] for path,value in stamps.items()}
        assert stamps == {str(path.resolve()): (digest(path), path.stat().st_mtime_ns) for path in expected}


@pytest.mark.parametrize('changed', ['chunk_000.npz', 'chunk_001.npz', 'interruption_checkpoint.json', 'resumed_process.json'])
def test_loader_resume_index_rejects_changed_bound_shards_or_exit_records(work, changed):
    _, folder = _loader_resume_fixture(work)
    target = folder/changed
    if changed == 'resumed_process.json':
        atomic_json(target, dict(exit_code=1, stderr='software injected failure'))
    else:
        target.write_bytes(b'changed software evidence')
    with pytest.raises(ValueError, match='hash mismatch|committed exit'):
        reporting._indirect_artifacts(work, {'T26': dict(status='DONE')})


def test_loader_resume_index_requires_observed_exit_but_preserves_unobserved_legacy_state(work):
    report, folder = _loader_resume_fixture(work, interrupted_exit_observed=False)
    indexed = reporting._indirect_artifacts(work, {'T26': dict(status='DONE')})
    initial = folder/'interrupted_process.json'
    assert not initial.exists() and str(initial.resolve()) not in indexed
    recorded = read_json(report)
    recorded.update(interrupted_exit=91, interrupted_exit_observed=True)
    atomic_json(report, recorded)
    with pytest.raises(FileNotFoundError):
        reporting._indirect_artifacts(work, {'T26': dict(status='DONE')})


def test_reproduction_prefers_existing_complete_b5_chain_without_changing_fallback():
    cases = [dict(id=f'task_{i}', arms=dict(B5=dict(run=f'run_{i}', selection=0))) for i in range(3)]
    executions = [
        dict(id='task_1', method='B5', planning_run='run_1', selected=0,
             result=dict(execution_status='EXECUTION_VALID', replay_status='REPLAY_VALID')),
        dict(id='task_0', method='B2', planning_run='run_0', selected=0,
             result=dict(execution_status='EXECUTION_VALID', replay_status='REPLAY_VALID')),
    ]
    assert reporting._reproduction_case(cases, executions) is cases[1]
    executions[0]['result']['replay_status'] = 'REPLAY_FAILED'
    assert reporting._reproduction_case(cases, executions) is cases[0]
    for case in cases:
        case['arms']['B5']['selection'] = None
    assert reporting._reproduction_case(cases, executions) is None


def test_negative_reproduction_uses_same_seed_and_has_no_execution_request(work, monkeypatch):
    import ffgd_v2_test96
    import numpy as np

    output = work.output
    original = output/'original/candidate_001/candidate.npz'
    fresh = output/'fresh/candidate_000/candidate.npz'
    for file in (original, fresh):
        file.parent.mkdir(parents=True)
        np.savez(file, control=np.zeros((24, 17)))
    rejection = dict(seed=734, status='REJECTED')
    verdict = dict(status='REJECTED', input_unchanged=True, gates=dict(task=False))
    for file, index in ((original, 1), (fresh, 0)):
        atomic_json(file.with_name('candidate.json'), dict(rejection, index=index, sampled=True, validated=True,
                                                            validation=verdict))
        atomic_json(file.with_name('validation.json'), verdict)
    original_stage = dict(run=str(original.parent.parent), selection=None,
                          records=[dict(status='PROCESS_TIMEOUT'), dict(rejection, candidate_index=1)])
    fresh_stage = dict(run=str(fresh.parent.parent), selection=None, records=[dict(rejection, candidate_index=0)])
    case = dict(id='software_task', arms=dict(B5=original_stage))
    negative = output/'ablations/e2e_smoke/formal_no_b5_strict_pass.json'
    atomic_json(negative, dict(scope='SOFTWARE_FIXTURE_ONLY'))
    fields = dict(primary_paired_contrasts={})
    analysis, comparison, _, execution = reporting._report_paths(work)
    atomic_json(analysis, fields)
    atomic_json(comparison, dict(cases=[case]))
    execution_config = output/'executions/test96/execution_config.json'
    atomic_json(execution_config, dict(physics_substeps=4))
    atomic_json(execution, dict(attempts=[], execution_config_sha256=digest(execution_config)))
    atomic_json(output/'baseline/manifest.json', dict(inputs={}))
    atomic_json(output/'baseline/resume_test.json', dict(actual_process_exit_codes=[91, 0, 0]))
    atomic_json(output/'ablations/guidance/comparison.json', dict(cases=[]))
    plan = dict(budget=dict(seeds=[733, 734, 735]))
    monkeypatch.setattr(reporting, '_study', lambda _: (
        output, {}, None, dict(guidance='G2', head_sha256='software'), plan, work.root, {}))
    monkeypatch.setattr(ffgd_v2_test96, 'analyze', lambda *_, **__: fields)
    monkeypatch.setattr(reporting, '_formal_no_b5_evidence', lambda _: (negative, {}))
    monkeypatch.setattr(reporting, '_regression_evidence', lambda _, receipt: (receipt, receipt))
    seen = []

    def run_again(_output, _folder, selected, methods, current_plan, *_):
        seen.append((selected['id'], methods, current_plan['budget']['seeds']))
        return dict(arms=dict(B5=fresh_stage))

    monkeypatch.setattr(reporting, '_evaluate_suite_task', run_again)
    reporting.verify_reproduction(work)

    report = read_json(output/'reports/reproduction.json')
    assert seen == [('software_task', {'B5': 'GUIDED_DIFFUSION'}, [734])]*2
    assert report['scope'] == 'FORMAL_NEGATIVE_RESULT'
    assert report['original_status'] == report['reproduced_status'] == 'REJECTED'
    assert report['replay']['execution_status'] == 'NOT_RUN_NO_PLAN'
    assert report['no_b5_evidence_sha256'] == digest(negative)


@pytest.mark.parametrize('scope,replay_status',[
    ('DEVELOPMENT_STRICT_PASS','REPLAY_VALID'),
    ('FORMAL_STRICT_PASS','REPLAY_VALID'),
    ('FORMAL_STRICT_PASS','REPLAY_FAILED'),
])
def test_reproduction_keeps_original_seed_and_checks_a_registered_native_chain(work, monkeypatch, scope, replay_status):
    import ffgd_v2_guidance_ablation
    import ffgd_v2_test96
    import numpy as np

    output = work.output
    original = output/'original/candidate_002/candidate.npz'
    fresh = output/'fresh/candidate_000/candidate.npz'
    for file in (original, fresh):
        file.parent.mkdir(parents=True)
        np.savez(file, control=np.zeros((24, 17)))
    accepted = dict(seed=731081,status='PLAN_VALID')
    original_stage = dict(run=str(original.parent.parent),selection=2,records=[{}, {}, accepted])
    fresh_stage = dict(run=str(fresh.parent.parent),selection=0,records=[accepted])
    guidance = output/'ablations/guidance'
    public = output/'dev_task/problem.json'
    atomic_json(public, {})
    cache = guidance/'tasks/dev-case/public_hint.json'
    atomic_json(cache, {})
    task = dict(id='dev-case',public_file=str(public))
    atomic_json(guidance/'comparison.json',dict(cases=[dict(task,stages={'G4':original_stage},order=['G4'])]))

    analysis, comparison, _, execution = reporting._report_paths(work)
    fields = dict(primary_paired_contrasts={})
    atomic_json(analysis,fields)
    formal=scope=='FORMAL_STRICT_PASS'
    case=dict(id='formal-case',arms=dict(B5=original_stage if formal else dict(selection=None)))
    atomic_json(comparison,dict(cases=[case]))
    execution_config = output/'executions/test96/execution_config.json'
    atomic_json(execution_config,dict(physics_substeps=4))
    original_native=dict(execution_status='EXECUTION_VALID',replay_status='REPLAY_VALID')
    attempts=[dict(id=case['id'],method='B5',planning_run=original_stage['run'],
                   selected=original_stage['selection'],result=original_native)] if formal else []
    atomic_json(execution,dict(attempts=attempts,execution_config_sha256=digest(execution_config)))
    atomic_json(output/'baseline/manifest.json',dict(inputs={}))
    atomic_json(output/'baseline/resume_test.json',dict(actual_process_exit_codes=[91,0,0]))
    plan = dict(budget=dict(seeds=[802541,802573,802577]))
    monkeypatch.setattr(reporting,'_study',lambda _: (output,{},None,dict(guidance='G4',head_sha256='software'),plan,work.root,{}))
    monkeypatch.setattr(ffgd_v2_test96,'analyze',lambda *_,**__: fields)
    seen = []
    regressions = []
    reproduced=dict(execution_status='EXECUTION_VALID',replay_status=replay_status)
    monkeypatch.setattr(reporting,'_reproduction_execution',lambda *_,**__: reproduced)

    def regression(_, receipt):
        regressions.append(receipt)
        return receipt,receipt

    def run_formal(_output, _folder, selected, methods, active, *_):
        seen.append((selected,methods,active['budget']['seeds']))
        return dict(arms=dict(B5=fresh_stage))

    def run_again(_folder, problem, method, active, _backend, _source):
        seen.append((problem,method,active['budget']['seeds'],active['public_hint_receipt']))
        return fresh_stage

    monkeypatch.setattr(reporting,'_regression_evidence',regression)
    monkeypatch.setattr(reporting,'_evaluate_suite_task',run_formal)
    monkeypatch.setattr(ffgd_v2_guidance_ablation,'run_budgeted_case',run_again)
    receipt=output/'reports/reproduction.json'
    if replay_status=='REPLAY_FAILED':
        with pytest.raises(ValueError,match='successful native execution and replay chain did not reproduce'):
            reporting.verify_reproduction(work)
        assert regressions==[]
    else:
        reporting.verify_reproduction(work)
        assert regressions==[receipt]
    result=read_json(receipt)
    assert (result['scope'],result['task'],result['seed'])==(scope,'formal-case' if formal else 'dev-case',731081)
    assert result['original_sha256'] == digest(original) and result['regenerated_sha256'] == digest(fresh)
    if formal:
        assert seen==[(case,{'B5':'GUIDED_DIFFUSION'},[731081])]*2
        assert result['native_verdict']['original_full_chain_reproduced'] is (replay_status=='REPLAY_VALID')
    else:
        assert seen==[(public,'GUIDED_DIFFUSION',[731081],dict(path=str(cache),sha256=digest(cache),strategy='PRIMARY'))]*2
        assert result['native_verdict']['original_full_chain_reproduced'] is None


@pytest.fixture
def reproduction_execution_cache(work, monkeypatch):
    """Complete software archive; no model loading, integration or CLI."""
    import numpy as np
    import ffgd_v2_test96
    from ffgd.contracts import Candidate
    from ffgd.v2.spec_execution import _runtime_path

    folder = work.output/'reports/reproduction_run/execution'
    runtime = _runtime_path(folder, work.output)
    plan = work.output/'reproduced_plan'
    candidate_dir = plan/'candidate_000'
    candidate_dir.mkdir(parents=True)
    candidate = Candidate(np.zeros((24, 17)), 1., 7)
    np.savez(candidate_dir/'candidate.npz', control=candidate.control, duration=1., seed=7)
    np.savez(plan/'initial_state.npz', state=np.array([1., 2.]), mask=7, model_hash='planning-model')
    atomic_json(plan/'planning_result.json', dict(status='PLAN_VALID', selected_index=0,
                records=[dict(status='PLAN_VALID', identity=candidate.identity)]))
    options = work.output/'executions/test96/execution_config.json'
    atomic_json(options, dict(physics_substeps=4))
    native, replay = runtime/'execution/runs/native', runtime/'replay/runs/independent'
    command = ['python', '-m', 'ffgd.cli', 'execute', '--run', str(plan), '--config', str(options)]
    atomic_json(native/'manifest.json', dict(command=command, end='done', status='PASSED'))
    atomic_json(native/'provenance.json', dict(planning_directory=str(plan), candidate_hash=candidate.identity,
                physics_dt=.25, physics_substeps=4, planning_model_hash='planning-model', execution_model_hash='native-model',
                profile=dict(replay_state_atol=1e-12)))
    trace = native/'execution.npz'
    np.savez(trace, control_points=candidate.control, duration=1., physics_dt=.25, mask=7, control_substeps=4,
             initial_state=np.array([1., 2.]), ctrl=np.zeros((4, 67)), states=np.zeros((5, 2)))
    acceptance = dict(status='EXECUTION_VALID', gates=dict(complete=True), task_errors=[])
    atomic_json(native/'acceptance.json', acceptance)
    atomic_json(native/'result.json', dict(passed=True, acceptance=acceptance))
    atomic_json(replay/'manifest.json', dict(command=['python', '-m', 'ffgd.cli', 'replay', '--run', str(native)],
                                             end='done', status='PASSED'))
    replay_report = dict(passed=True, source=str(native), source_file=trace.name, source_sha256=digest(trace),
                         model_hash='native-model',
                         replay=dict(steps=4, max_state_abs=0., state_restore_calls=1, per_frame_state_injection=False))
    atomic_json(replay/'result.json', replay_report)
    result = dict(plan_status='PLAN_VALID', selection=0, execution_status='EXECUTION_VALID', replay_status='REPLAY_VALID',
                  execution_run=str(native), execution_gates=acceptance['gates'], execution_task_errors=[],
                  execution_sha256=digest(trace), recorded_trace=trace.name, execution_steps=4, planned_steps=4,
                  selected_candidate_hash=candidate.identity, replay_run=str(replay), replay_report=replay_report)
    atomic_json(folder/'closed_loop.json', result)
    monkeypatch.setattr(ffgd_v2_test96, 'invoke_cli', lambda *_, **__: pytest.fail('Cached reproduction launched a CLI'))
    stage = dict(run=str(plan), selection=0)
    frozen_config = digest(options)

    def check(current_stage=None, config_sha256=frozen_config):
        return reporting._reproduction_execution(folder, stage if current_stage is None else current_stage, options,
                                                  work.root, campaign_output=work.output, config_sha256=config_sha256)

    return dict(check=check, stage=stage, result=result, config=options, plan=plan, trace=trace,
                replay=replay, folder=folder)


def test_reproduction_reuses_matching_native_cache_without_writes(reproduction_execution_cache, work):
    case = reproduction_execution_cache
    files = [path for path in work.output.rglob('*') if path.is_file()]
    before = {path: (digest(path), path.stat().st_mtime_ns) for path in files}
    assert case['check']() == case['result']
    assert case['check']() == case['result']
    assert before == {path: (digest(path), path.stat().st_mtime_ns) for path in files}


@pytest.mark.parametrize('changed', ['selection', 'plan', 'config', 'recorded_config', 'candidate', 'replay_digest'])
def test_reproduction_rejects_native_cache_for_different_inputs(reproduction_execution_cache, changed):
    import numpy as np

    case = reproduction_execution_cache
    stage = dict(case['stage'])
    config_hash = digest(case['config'])
    message = 'Execution selection changed'
    if changed == 'selection':
        stage['selection'] = 1
    elif changed == 'plan':
        stage['run'] = str(case['plan'].with_name('different_plan'))
        message = 'did not run the registered plan'
    elif changed in ('config', 'recorded_config'):
        atomic_json(case['config'], dict(physics_substeps=1))
        message = 'Digest mismatch'
        if changed == 'recorded_config':
            config_hash = digest(case['config'])
            message = 'different frozen physics configuration'
    elif changed == 'candidate':
        np.savez(case['plan']/'candidate_000/candidate.npz', control=np.ones((24, 17))*.01, duration=1., seed=7)
        message = 'provenance differs from the selected candidate'
    else:
        changed_report = dict(case['result']['replay_report'], source_sha256='0'*64)
        atomic_json(case['replay']/'result.json', changed_report)
        atomic_json(case['folder']/'closed_loop.json', dict(case['result'], replay_report=changed_report))
        message = 'consumed different trace bytes'
    with pytest.raises(ValueError, match=message):
        case['check'](stage, config_sha256=config_hash)


def test_physical_evidence_limit_checks_frozen_inputs_and_rejects_conflicting_negative(work):
    output = work.output
    freeze = output/'ablations/freeze_manifest.json'
    comparison = output/'benchmarks/test96/comparison.json'
    audit = output/'benchmarks/test96/audit.json'
    for file in (freeze, comparison, audit):
        atomic_json(file, dict(scope='SOFTWARE_FIXTURE'))
    limit = output/'ablations/e2e_smoke/formal_b5_observation_insufficient.json'
    atomic_json(limit, dict(schema='ffgd_formal_b5_observation_insufficient_v1',
                            scope='FROZEN_TEST96_INSUFFICIENT_PHYSICAL_EVIDENCE', requested_candidates=1728,
                            freeze_sha256=digest(freeze), comparison_path=str(comparison),
                            comparison_sha256=digest(comparison), audit_path=str(audit), audit_sha256=digest(audit)))
    assert reporting._formal_b5_observation_limit(output) == limit

    atomic_json(limit.with_name('formal_no_b5_strict_pass.json'), dict(scope='SOFTWARE_FIXTURE'))
    with pytest.raises(ValueError, match='Conflicting or incomplete'):
        reporting._formal_b5_observation_limit(output)


def test_planning_timeout_indexes_original_attempt_without_a_success_gate(work):
    folder = work.output/'benchmarks/test96/tasks/task_0/B5'
    folder.mkdir(parents=True)
    identity = sha256(folder.relative_to(work.output).as_posix().encode('utf-8')).hexdigest()[:20]
    terminal = work.output/'cli_runtime'/identity/'attempt_1/terminal_failure.json'
    attempt = dict(run=None, status='PROCESS_TIMEOUT', exit_code=124, elapsed_seconds=1.)
    atomic_json(folder/'attempt_1.json', attempt)
    (folder/'attempt_1.log').write_text('timed out', encoding='utf-8')
    atomic_json(terminal, dict(command=['frozen command'], outcome=attempt))
    stage = dict(run=None, runtime_attempts=[attempt])
    reference = work.output/'benchmarks/test96/references/task_0.json'
    atomic_json(reference, dict(scope='SOFTWARE_FIXTURE'))
    atomic_json(folder/'plan.json', dict(public_hint_receipt=dict(path=str(reference),sha256=digest(reference))))
    atomic_json(folder/'verified_stage.json', stage)
    files = {}
    reporting._planning_artifacts(stage, files, request_folder=folder, campaign_output=work.output)
    indexed = (folder/'attempt_1.json', folder/'attempt_1.log', terminal,
               folder/'plan.json', folder/'verified_stage.json', reference)
    assert files == {str(path.resolve()):digest(path) for path in indexed}
    atomic_json(folder/'verified_stage.json', dict(stage, selection=0))
    with pytest.raises(ValueError, match='differs from its verified request'):
        reporting._planning_artifacts(stage, {}, request_folder=folder, campaign_output=work.output)
    atomic_json(folder/'verified_stage.json', stage)
    atomic_json(terminal, dict(command=['frozen command'], outcome=dict(attempt, exit_code=0)))
    with pytest.raises(ValueError, match='differs from its original receipt'):
        reporting._planning_artifacts(stage, {}, request_folder=folder, campaign_output=work.output)


def test_delivery_index_retains_blocked_application_attempt(work):
    application = work.output/'executions/applications/continuum_waypoints'
    request = application/'planning'
    identity = sha256(request.relative_to(work.output).as_posix().encode('utf-8')).hexdigest()[:20]
    terminal = work.output/'cli_runtime'/identity/'attempt_1/terminal_failure.json'
    attempt = dict(run=None, status='PROCESS_TIMEOUT', exit_code=124, elapsed_seconds=1.)
    atomic_json(request/'attempt_1.json', attempt)
    (request/'attempt_1.log').write_text('timed out in software fixture', encoding='utf-8')
    atomic_json(terminal, dict(command=['frozen command'], outcome=attempt))
    public = application/'fixture/problem.json'
    atomic_json(public, dict(scope='SOFTWARE_FIXTURE'))
    partial = terminal.parent/'runs/interrupted/candidate_000/candidate.npz'
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b'incomplete software fixture')
    report = application/'result.json'
    atomic_json(report, dict(public_problem=str(public), problem_sha256=digest(public),
                             planning=dict(run=None, runtime_attempts=[attempt]), native_outcomes={},
                             trajectory_evidence=dict(complete=[], incomplete=[dict(path=str(partial),
                                                                                    sha256=digest(partial))])))

    indexed = reporting._indirect_artifacts(work, {'T63': {'status': 'BLOCKED'}})
    assert indexed[str(report.resolve())] == digest(report)
    assert indexed[str(public.resolve())] == digest(public)
    assert indexed[str(terminal.resolve())] == digest(terminal)
    assert indexed[str(partial.resolve())] == digest(partial)
    partial.write_bytes(b'changed incomplete software fixture')
    with pytest.raises(ValueError, match='Indirect artifact hash mismatch'):
        reporting._indirect_artifacts(work, {'T63': {'status': 'BLOCKED'}})


def test_close_report_keeps_measured_application_block_distinct_from_pending(work):
    records = {task: dict(status='DONE') for task in reporting.TASKS}
    records['T63'] = dict(status='BLOCKED', summary='Software fixture ran out of resources before sampling.')
    records['T70'] = dict(status='NOT_STARTED')
    atomic_json(work.output/'campaign_state.json', dict(work_units=records))
    atomic_json(work.output/'benchmarks/test96/analysis.json',
                dict(methods=dict(B5=dict(candidate_passes=0, candidates=1, tasks_passed=0, tasks=1))))
    atomic_json(work.output/'executions/test96/replay_report.json', dict(requested=0))
    atomic_json(work.output/'executions/applications/continuum_waypoints/result.json',
                dict(native_outcomes=dict(plan_status='BLOCKED_BEFORE_TRAJECTORY',
                                          execution_status='NOT_RUN_NO_PLAN', replay_status='NOT_RUN_NO_PLAN')))

    with pytest.raises(ValueError, match='pending evidence'):
        reporting.close_campaign(work)
    report = (work.output/'reports/final_report.md').read_text(encoding='utf-8')
    assert 'continuum_waypoints](../executions/applications/continuum_waypoints/result.json) | BLOCKED' in report
    assert 'T63 受阻。** Software fixture ran out of resources before sampling.' in report
    assert '仍待核验的任务为 T70。' in report
    assert '| 裸扩散近似末端位姿 | 待核验 | 待核验 | 待核验 |' in report
    assert 'T53 缺少登记统计或裁决覆盖' in report


def test_replay_index_accepts_negative_verdict_but_rejects_changed_source(work, monkeypatch):
    run, replay = work.output/'native', work.output/'replay'
    run.mkdir()
    replay.mkdir()
    for directory in (run, replay):
        atomic_json(directory/'manifest.json', dict(scope='SOFTWARE_FIXTURE'))
        (directory/'source.zip').write_bytes(b'software fixture source')
    for name in ('result.json', 'validation_before_execution.json', 'execution.json', 'acceptance.json'):
        atomic_json(run/name, dict(status='FAILED'))
    atomic_json(run/'provenance.json', dict(planning_directory='saved-planning'))
    trace = run/'execution_partial.npz'
    trace.write_bytes(b'partial software fixture')
    verdict = dict(passed=False, source=str(run), source_file=trace.name, source_sha256=digest(trace))
    atomic_json(replay/'result.json', verdict)
    observed_plans = []
    monkeypatch.setattr(reporting, '_planning_artifacts', lambda stage, files: observed_plans.append(stage['run']))
    result = dict(execution_run=str(run), recorded_trace='execution_partial.npz',
                  execution_sha256=digest(run/'execution_partial.npz'), replay_run=str(replay), replay_report=verdict,
                  execution_status='FAILED', replay_status='REPLAY_FAILED')
    files = {}
    reporting._execution_artifacts(result, files, require_replay_digest=True)
    assert observed_plans == ['saved-planning']
    assert str((run/'execution_partial.npz').resolve()) in files
    atomic_json(replay/'result.json', dict(verdict, source_file='execution.npz'))
    with pytest.raises(ValueError, match='Replay source differs'):
        reporting._execution_artifacts(result, {})
    atomic_json(replay/'result.json', verdict)
    trace.write_bytes(b'replacement with the same path')
    with pytest.raises(ValueError, match='Replay source digest differs'):
        reporting._execution_artifacts(dict(result, execution_sha256=digest(trace)), {})
    legacy = {key: value for key, value in verdict.items() if key != 'source_sha256'}
    atomic_json(replay/'result.json', legacy)
    with pytest.raises(ValueError, match='Replay source digest differs'):
        reporting._execution_artifacts(dict(result, replay_report=legacy, execution_sha256=digest(trace)), {},
                                      require_replay_digest=True)


def test_replay_index_keeps_recovered_trace_and_both_failure_stages(work, monkeypatch):
    folder = work.output/'executions/test96/task_0/B5'
    identity = sha256(folder.relative_to(work.output).as_posix().encode('utf-8')).hexdigest()[:20]
    runtime = work.output/'cli_runtime'/identity
    run, replay = runtime/'execution/runs/native', runtime/'replay/runs/independent'
    for directory in (run, replay):
        directory.mkdir(parents=True)
        atomic_json(directory/'manifest.json', dict(scope='SOFTWARE_FIXTURE'))
        (directory/'source.zip').write_bytes(b'software evidence')
    atomic_json(run/'provenance.json', dict(planning_directory='saved-planning'))
    trace = run/'execution_partial.npz'
    trace.write_bytes(b'partial software fixture')
    failure = dict(run=None, status='PROCESS_TIMEOUT', exit_code=124)
    terminal = runtime/'execution/terminal_failure.json'
    atomic_json(terminal, dict(command=['execute fixture'], outcome=failure))
    atomic_json(folder/'execution_receipt.json', failure)
    atomic_json(folder/'replay_receipt.json', dict(run=str(replay)))
    (folder/'native_execution.log').write_text('process deadline', encoding='utf-8')
    (folder/'independent_replay.log').write_text('replay deadline', encoding='utf-8')
    replay_error = replay/'error.txt'
    replay_error.write_text('RuntimeError: RESOURCE_WALL_BUDGET_EXHAUSTED', encoding='utf-8')
    result = dict(execution_process_failure=failure, execution_run=str(run), recorded_trace=trace.name,
                  execution_sha256=digest(trace), execution_status='NATIVE_PROCESS_FAILED',
                  replay_run=str(replay), replay_resource_error='RESOURCE_WALL_BUDGET_EXHAUSTED',
                  replay_status='REPLAY_INCOMPLETE_BUDGET')
    atomic_json(folder/'closed_loop.json', result)
    monkeypatch.setattr(reporting, '_planning_artifacts', lambda stage, files: None)

    files = {}
    reporting._execution_artifacts(result, files, request_folder=folder, campaign_output=work.output)
    for path in (trace, terminal, replay_error, folder/'closed_loop.json',
                 folder/'execution_receipt.json', folder/'replay_receipt.json',
                 folder/'native_execution.log', folder/'independent_replay.log'):
        assert files[str(path.resolve())] == digest(path)
    trace.write_bytes(b'changed software evidence')
    with pytest.raises(ValueError, match='Indirect artifact hash mismatch'):
        reporting._execution_artifacts(result, {}, request_folder=folder, campaign_output=work.output)


def test_delivery_index_checks_frozen_inputs_and_native_audit_receipts(work):
    frozen = work.output/'benchmarks/test96/frozen'
    public = frozen/'frozen/task_0/public/problem.json'
    atomic_json(public, dict(scope='SOFTWARE_FIXTURE'))
    initial = public.parent/'initial_state.npz'
    initial.write_bytes(b'software fixture snapshot')
    offline = public.parent.parent/'offline'
    offline.mkdir()
    (offline/'anchor.npz').write_bytes(b'software fixture anchor')
    atomic_json(offline/'anchor.json', dict(anchor_sha256=digest(offline/'anchor.npz')))
    atomic_json(offline/'task_attempts.json', [])
    atomic_json(frozen/'manifest.json', dict(
        problems=[dict(id='task_0', path=public.relative_to(frozen).as_posix(), sha256=digest(public),
                       initial_state_sha256=digest(initial),
                       admissions=[dict(ledger=(offline/'task_attempts.json').relative_to(frozen).as_posix())])],
        witness_index=[dict(task='task_0', private_identity_sha256=digest(offline/'anchor.json'),
                            anchor_sha256=digest(offline/'anchor.npz'))]))
    audit = work.output/'datasets/native_audit_records/row.json'
    atomic_json(audit, dict(scope='SOFTWARE_FIXTURE', certificate=dict(status='PLAN_VALID')))
    atomic_json(work.output/'datasets/native_audit.json', dict(records=[dict(path=str(audit), sha256=digest(audit))]))
    records = dict(T25=dict(status='DONE'), T50=dict(status='DONE'))
    files = reporting._indirect_artifacts(work, records)
    assert str(initial.resolve()) in files and str(audit.resolve()) in files
    assert files[str((offline/'anchor.npz').resolve())] == digest(offline/'anchor.npz')
    initial_bytes = initial.read_bytes()
    initial.write_bytes(b'changed initial state')
    with pytest.raises(ValueError, match='Indirect artifact hash mismatch'):
        reporting._indirect_artifacts(work, records)
    initial.write_bytes(initial_bytes)
    (offline/'anchor.npz').write_bytes(b'replaced private witness')
    atomic_json(offline/'anchor.json', dict(anchor_sha256=digest(offline/'anchor.npz')))
    with pytest.raises(ValueError, match=r'Indirect artifact hash mismatch: .*anchor\.json$'):
        reporting._indirect_artifacts(work, records)


def test_delivery_index_preserves_main_inference_recovery_history(work):
    folder = work.output/'checkpoints/main_inference'
    public = folder/'problem.json'
    atomic_json(public, dict(scope='SOFTWARE_FIXTURE'))
    protocol = folder/'protocol.json'
    atomic_json(protocol, dict(inputs={str(public): digest(public)}, max_process_retries=2))
    log = folder/'timeout.log'
    log.write_text('recorded fixture timeout', encoding='utf-8')
    first = folder/'inference_receipt.json'
    atomic_json(first, dict(revision=0, protocol_sha256=digest(protocol), previous=None,
                            status='RESOURCE_BLOCK_BEFORE_CANDIDATE', candidate=None,
                            stage=dict(run=None, run_files={str(log): digest(log)})))
    successful = folder/'retries/retry_001/inference_receipt.json'
    successful.parent.mkdir(parents=True)
    candidate = successful.parent/'candidate.npz'
    candidate.write_bytes(b'software fixture candidate')
    stage = dict(run=None, run_files={})
    atomic_json(successful, dict(revision=1, protocol_sha256=digest(protocol),
                                 previous=dict(path=str(first), sha256=digest(first)),
                                 status='FINITE_PUBLIC_CANDIDATE', stage=stage,
                                 candidate=dict(path=str(candidate), sha256=digest(candidate))))
    smoke = dict(stage=stage, candidate_sha256=digest(candidate),
                 recovery_receipt=dict(path=str(successful), sha256=digest(successful)))
    files = {}
    reporting._main_inference_artifacts(smoke, protocol, files)
    for artifact in (public, protocol, first, successful, candidate, log):
        assert files[str(artifact.resolve())] == digest(artifact)
    log.write_text('replaced timeout record', encoding='utf-8')
    with pytest.raises(ValueError, match=r'Indirect artifact hash mismatch: .*timeout\.log$'):
        reporting._main_inference_artifacts(smoke, protocol, {})
