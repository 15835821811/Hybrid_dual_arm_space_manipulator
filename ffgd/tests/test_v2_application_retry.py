from copy import deepcopy
from types import SimpleNamespace

import pytest

from ffgd.orchestration import atomic_json
from ffgd.v2 import spec_execution, spec_reporting
from ffgd.v2.campaign import BlockedWork
from ffgd.v2.history import digest, read_json


@pytest.fixture
def application(tmp_path, monkeypatch):
    import ffgd_v2_guidance_ablation

    root, output = tmp_path/'checkout', tmp_path/'campaign'
    app = output/'executions/applications/rigid_approach'
    settings_file = root/'configs/ffgd/v2/applications.json'
    source = root/'approach.json'
    profile, freeze = root/'profile.json', output/'ablations/freeze_manifest.json'
    execution = output/'executions/test96/execution_config.json'
    checkpoint = output/'model.pt'
    settings = dict(pre_capture_source=source.name,candidate_seeds=[11,13],fixture_seed=17,
                    max_application_wall_seconds=100,application_physical_budget=dict(gradient_evaluations=18))
    atomic_json(settings_file,settings)
    atomic_json(source,dict(initial={},task=dict(duration=8.,terminal_policy='free')))
    atomic_json(profile,dict(absolute_tolerance=1e-10))
    atomic_json(freeze,dict(head_sha256='source-hash'))
    atomic_json(execution,dict(drive='frozen'))
    checkpoint.write_bytes(b'controlled-checkpoint-bytes')
    atomic_json(checkpoint.with_suffix('.identity.json'),dict(sha256=digest(checkpoint)))
    plan = dict(profile=str(profile),checkpoint=str(checkpoint),budget=dict(sampling={}))
    monkeypatch.setattr(spec_execution,'_study',lambda _: (output,None,freeze,read_json(freeze),deepcopy(plan),root,{}))
    monkeypatch.setattr(spec_execution,'reference_receipt',lambda _, path, policy: atomic_json(path,policy) if not path.is_file() else None)
    monkeypatch.setattr(spec_reporting,'write_application_recovery_supplement',lambda *_: None,raising=False)
    requests = []

    def plan_call(folder, problem, method, config, backend, source, *, runtime_root):
        requests.append((folder,problem,deepcopy(config),runtime_root))
        atomic_json(folder/'plan.json',config)
        status = 'PROCESS_TIMEOUT' if len(requests)==1 else 'REJECTED'
        return dict(run=None,selection=None,records=[dict(candidate_index=index,seed=seed,status=status)
                                                     for index,seed in enumerate(settings['candidate_seeds'])])

    monkeypatch.setattr(ffgd_v2_guidance_ablation,'run_budgeted_case',plan_call)
    return SimpleNamespace(root=root,output=output),app,requests,execution


def test_application_retry_separates_attempts_and_resumes_both_without_relaunch(application,monkeypatch):
    work, app, requests, _ = application
    with pytest.raises(BlockedWork):
        spec_execution.run_approach(work)
    original = app/'result.json'
    protocol = app/'protocol.json'
    assert spec_execution.application_resource_receipt(work.output,'T62',0) == original
    old_sha, protocol_sha = digest(original), digest(protocol)
    with pytest.raises(BlockedWork):
        spec_execution.run_approach(work)
    assert len(requests) == 1

    work.application_retry = 1
    retry = app/'retries/retry_001'

    def publish_supplement(_, name, attempt):
        assert name == 'rigid_approach' and attempt == retry and (attempt/'result.json').is_file()
        supplement = attempt/'delivery_supplement.json'
        if not supplement.is_file():
            atomic_json(supplement,dict(revision=1))
        return supplement

    monkeypatch.setattr(spec_reporting,'write_application_recovery_supplement',publish_supplement)
    result = spec_execution.run_approach(work)
    assert result['outputs'] == (retry/'result.json',retry/'delivery_supplement.json')
    assert requests[0][1:3] == requests[1][1:3]
    assert requests[1][0] == retry/'planning'
    assert requests[0][3] != requests[1][3]
    receipt = read_json(retry/'result.json')
    assert receipt['application_protocol'] == dict(path=str(protocol),sha256=protocol_sha)
    assert receipt['previous_result'] == dict(path=str(original),sha256=old_sha)
    assert digest(original) == old_sha and digest(protocol) == protocol_sha
    assert spec_execution.run_approach(work) == result
    work.application_retry = 2
    with pytest.raises(ValueError,match='prior pre-trajectory resource block'):
        spec_execution.run_approach(work)
    assert len(requests) == 2


def test_application_retry_stops_before_planning_when_a_frozen_input_changes(application):
    work, app, requests, execution = application
    with pytest.raises(BlockedWork):
        spec_execution.run_approach(work)
    old_sha = digest(app/'result.json')
    atomic_json(execution,dict(drive='changed'))
    work.application_retry = 1
    with pytest.raises(ValueError,match='Digest mismatch'):
        spec_execution.run_approach(work)
    assert len(requests) == 1 and digest(app/'result.json') == old_sha
    assert not (app/'retries/retry_001').exists()


def test_application_retry_binds_legacy_blocked_result_without_rewriting_it(application):
    work, app, requests, _ = application
    with pytest.raises(BlockedWork):
        spec_execution.run_approach(work)
    original = app/'result.json'
    result = read_json(original)
    # Model the historical disk format, including absence of an input protocol.
    for name in ('application_retry','application_protocol','previous_result'):
        result.pop(name)
    atomic_json(original,result)
    (app/'protocol.json').unlink()
    old_sha = digest(original)
    work.application_retry = 1
    spec_execution.run_approach(work)
    assert len(requests) == 2
    assert digest(original) == old_sha and (app/'protocol.json').is_file()
    assert read_json(app/'retries/retry_001/result.json')['previous_result']['sha256'] == old_sha


@pytest.mark.parametrize('changed_trace',[False,True])
def test_application_renders_verified_native_prefix(application,monkeypatch,changed_trace):
    import ffgd_v2_guidance_ablation
    import ffgd_v2_render

    work, app, _, _ = application
    plan, execution = app/'software_plan', app/'software_execution'
    atomic_json(plan/'planning_manifest.json',dict(network_task_view=dict(name='terminal_pair')))
    trace = execution/'execution_partial.npz'
    execution.mkdir()
    trace.write_bytes(b'controlled native prefix')
    outcome = dict(plan_status='PLAN_VALID',execution_status='NATIVE_PROCESS_FAILED',replay_status='REPLAY_PARTIAL_MATCH',
                   execution_run=str(execution),recorded_trace=trace.name,execution_sha256=digest(trace),execution_steps=8)
    if changed_trace:
        trace.write_bytes(b'different native prefix')
    stage = dict(run=str(plan),selection=0,records=[dict(status='PLAN_VALID')])
    evidence = dict(complete=[dict(path=str(plan/'candidate.npz'))],incomplete=[],
                    resource_block_before_trajectory=False,source_artifacts_sha256={})
    monkeypatch.setattr(ffgd_v2_guidance_ablation,'run_budgeted_case',lambda *_, **__: stage)
    monkeypatch.setattr(spec_execution,'_application_trajectory_evidence',lambda *_, **__: evidence)
    monkeypatch.setattr(spec_execution,'_execution_result',lambda *_, **__: outcome)
    render_calls = []

    def render(source,target,*,recorded_trace):
        assert source == execution and recorded_trace == trace.name
        render_calls.append(recorded_trace)
        output = target/'world_motion.pdf'
        target.mkdir(parents=True)
        output.write_bytes(b'controlled visualization output')
        return [output]

    monkeypatch.setattr(ffgd_v2_render,'render_saved_execution',render)
    report = app/'result.json'
    if changed_trace:
        with pytest.raises(ValueError,match='Digest mismatch'):
            spec_execution.run_approach(work)
        assert not report.exists() and render_calls == []
    else:
        result = spec_execution.run_approach(work)
        original_sha = digest(report)
        assert result['outputs'] == (report,app/'visualization/world_motion.pdf')
        assert read_json(report)['native_outcomes'] == outcome
        assert spec_execution.run_approach(work) == result
        assert digest(report) == original_sha and render_calls == [trace.name]
