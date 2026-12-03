"""Check native campaign accounting after a control ledger has been saved."""
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ffgd import artifact_checks, execution, execution_acceptance
from ffgd.contracts import Candidate
from ffgd.orchestration import atomic_json
from ffgd.v2.history import digest
from ffgd.v2.spec_execution import _audit_native_attempt


@pytest.mark.parametrize('replay_budget_exhausted', [False, True])
def test_execution_timeout_retains_saved_inputs_for_replay(monkeypatch, tmp_path, replay_budget_exhausted):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]/'scripts'))
    wrapper = import_module('ffgd_v2_test96')
    planning = tmp_path/'plan'
    selected = planning/'candidate_000'
    selected.mkdir(parents=True)
    candidate = Candidate(np.zeros((24, 17)), 1., 9)
    np.savez_compressed(selected/'candidate.npz', control=candidate.control, duration=1., seed=9)
    initial = np.array([1., 2.])
    np.savez_compressed(planning/'initial_state.npz', state=initial, mask=7, model_hash='planning-model')
    atomic_json(planning/'planning_result.json', dict(status='PLAN_VALID', selected_index=0,
                records=[dict(identity=candidate.identity, status='PLAN_VALID')]))
    options = tmp_path/'execution_config.json'
    request = tmp_path/'method'
    runtime = tmp_path/'runtime'
    native = runtime/'execution/runs/interrupted'
    replay = runtime/'replay/runs/independent'
    execute_command = ['python', '-m', 'ffgd.cli', 'execute', '--run', str(planning), '--config', str(options)]
    replay_command = ['python', '-m', 'ffgd.cli', 'replay', '--run', str(native)]
    failure = dict(run=None, status='PROCESS_TIMEOUT', exit_code=124, elapsed_seconds=10.)
    atomic_json(native/'manifest.json', dict(command=execute_command, status='RUNNING'))
    atomic_json(runtime/'execution/terminal_failure.json', dict(command=execute_command, outcome=failure))
    atomic_json(native/'provenance.json', dict(planning_directory=str(planning), candidate_hash=candidate.identity,
                physics_dt=.25, physics_substeps=1, planning_model_hash='planning-model', execution_model_hash='native-model',
                profile=dict(replay_state_atol=1e-12)))
    trace = native/'execution_partial.npz'
    np.savez_compressed(trace, control_points=candidate.control, duration=1., physics_dt=.25, mask=7, control_substeps=1,
                        initial_state=initial, ctrl=np.zeros((2, 67)), states=np.zeros((3, 2)))
    atomic_json(replay/'manifest.json', dict(command=replay_command, end='done',
                status='FAILED_NEEDS_FIX' if replay_budget_exhausted else 'PASSED'))
    if replay_budget_exhausted:
        (replay/'error.txt').write_text('RuntimeError: RESOURCE_WALL_BUDGET_EXHAUSTED\n', encoding='utf-8')
    else:
        atomic_json(replay/'result.json', dict(passed=True, source=str(native), source_file=trace.name, model_hash='native-model',
                    source_sha256=digest(trace),
                    replay=dict(steps=2, max_state_abs=0., state_restore_calls=1, per_frame_state_injection=False)))
    calls = []

    def invoke(_output, _prefix, *args, **_settings):
        calls.append(args)
        return failure if args[0] == 'execute' else dict(run=str(replay))

    monkeypatch.setattr(wrapper, 'invoke_cli', invoke)
    stage = dict(selection=0, run=str(planning))
    result = wrapper._execute_and_replay(request, stage, options, tmp_path, runtime_root=runtime)
    assert result['execution_status'] == 'NATIVE_PROCESS_FAILED'
    assert (result['execution_steps'], result['planned_steps']) == (2, 4)
    assert result['execution_sha256'] == digest(trace)
    expected = 'REPLAY_INCOMPLETE_BUDGET' if replay_budget_exhausted else 'REPLAY_PARTIAL_MATCH'
    assert result['replay_status'] == expected
    assert wrapper._execute_and_replay(request, stage, options, tmp_path, runtime_root=runtime) == result
    assert [args[0] for args in calls] == ['execute', 'replay']
    attempt = dict(selected=0, planning_run=str(planning), result=result)
    _audit_native_attempt(request, runtime, attempt, options)
    fabricated = dict(attempt, result=dict(result, replay_status='REPLAY_VALID', replay_run=None))
    with pytest.raises(ValueError, match='Independent replay was not recorded'):
        _audit_native_attempt(request, runtime, fabricated, options)
    if not replay_budget_exhausted:
        with np.load(trace,allow_pickle=False) as data:
            replaced = {key:data[key] for key in data.files}
        replaced['ctrl'][0,0] = 1.
        np.savez_compressed(trace,**replaced)
        changed = dict(result,execution_sha256=digest(trace))
        assert changed['execution_sha256'] != result['replay_report']['source_sha256']
        with pytest.raises(ValueError,match='consumed different trace bytes'):
            _audit_native_attempt(request,runtime,dict(attempt,result=changed),options)
        cached = request/'closed_loop.json'
        atomic_json(cached,changed)
        with pytest.raises(ValueError,match='consumed different trace bytes'):
            wrapper._execute_and_replay(request,stage,options,tmp_path,runtime_root=runtime)
        cached.unlink()
        with pytest.raises(ValueError,match='consumed different trace bytes'):
            wrapper._execute_and_replay(request,stage,options,tmp_path,runtime_root=runtime)
        assert [args[0] for args in calls] == ['execute','replay']


def test_replay_certificate_hashes_the_same_bytes_that_were_loaded(tmp_path,monkeypatch):
    root = tmp_path/'execution'
    trace = root/'execution_partial.npz'
    state = np.array([1.,2.])
    atomic_json(root/'provenance.json',dict(planning_directory=str(tmp_path/'planning'),
                execution_model_hash='software-model',profile=dict(replay_state_atol=1.e-12)))
    original = dict(initial_state=state,ctrl=np.array([[.25]]),states=np.zeros((2,2)))
    np.savez_compressed(trace,**original)
    consumed_hash = digest(trace)
    robot = SimpleNamespace(model_hash='software-model')
    snapshot = SimpleNamespace(state=state)
    monkeypatch.setattr(artifact_checks,'load_problem',lambda _: (robot,snapshot,None,None))
    monkeypatch.setattr(execution,'refine_physics',lambda model,initial,_: (model,initial))
    monkeypatch.setattr(execution_acceptance,'inspect_state_bounds',lambda *_: dict(gates=dict(software_fixture=True)))

    def replay(_,bundle,__):
        assert bundle['ctrl'][0,0] == .25
        np.savez_compressed(trace,**dict(original,ctrl=np.array([[.75]])))
        return dict(max_state_abs=0.)

    monkeypatch.setattr(artifact_checks,'replay',replay)
    result = artifact_checks.replay_saved(tmp_path,root)
    assert result['source_file'] == trace.name and result['source_sha256'] == consumed_hash
    assert result['source_sha256'] != digest(trace)
