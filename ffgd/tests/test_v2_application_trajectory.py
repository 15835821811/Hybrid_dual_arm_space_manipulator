from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from ffgd.contracts import Candidate, Snapshot
from ffgd.orchestration import atomic_json
from ffgd.v2.history import read_json
from ffgd.v2.spec_execution import _application_trajectory_evidence


@pytest.fixture
def interrupted_application(tmp_path,monkeypatch):
    from ffgd import problem_io

    runtime = tmp_path/'runtime'
    attempt = runtime/'attempt_1'
    run = attempt/'runs'/'interrupted'
    folder = run/'candidate_000'
    folder.mkdir(parents=True)
    public, planning = tmp_path/'problem.json', tmp_path/'plan.json'
    submitted = dict(id='public_case',initial={},task=dict(duration=8.))
    atomic_json(public,submitted)
    atomic_json(planning,{'application':'fixture'})
    snapshot = Snapshot('model',31,np.arange(4,dtype=np.float64))
    monkeypatch.setattr(problem_io,'load_problem',lambda path: (None,snapshot,SimpleNamespace(duration=8.),submitted))
    command = ['controlled-python','-m','ffgd.cli','plan','--config',str(planning),'--task',str(public)]
    failure = dict(run=None,exit_code=124,status='PROCESS_TIMEOUT')
    atomic_json(attempt/'terminal_failure.json',dict(command=command,outcome=failure))
    atomic_json(run/'manifest.json',dict(command=command,source_hash='planner'))
    atomic_json(run/'submitted_problem.json',submitted)
    atomic_json(run/'planning_manifest.json',dict(initial_state_hash=sha256(snapshot.state.tobytes()).hexdigest(),robot_model_hash=snapshot.model_hash))
    candidate = Candidate(np.zeros((24,17)),8.,123)
    atomic_json(folder/'candidate.json',dict(index=0,seed=123,status='STARTED'))
    trajectory = dict(control=candidate.control,duration=candidate.duration,seed=candidate.seed,
                      initial_state=snapshot.state,mask=snapshot.mask,model_hash=snapshot.model_hash)
    np.savez(folder/'candidate.npz',**trajectory)
    stage = dict(run=None,runtime_attempts=[failure],records=[dict(candidate_index=0,seed=123,status='PROCESS_TIMEOUT')])
    return stage,runtime,public,planning,run,trajectory


def test_interrupted_application_binds_candidate_to_its_public_request(interrupted_application):
    stage,runtime,public,planning,run,trajectory = interrupted_application
    evidence = _application_trajectory_evidence(stage,runtime,public,planning_file=planning,source='planner')
    assert evidence['complete'][0]['seed'] == trajectory['seed']
    assert str(run/'submitted_problem.json') in evidence['source_artifacts_sha256']
    assert not evidence['resource_block_before_trajectory']


@pytest.mark.parametrize('mismatch',['task','initial_state','model_hash','command','source'])
def test_interrupted_application_rejects_unrelated_or_altered_archives(interrupted_application,mismatch):
    stage,runtime,public,planning,run,trajectory = interrupted_application
    if mismatch == 'task':
        atomic_json(run/'submitted_problem.json',dict(id='other_case',initial={},task=dict(duration=8.)))
    elif mismatch == 'initial_state':
        np.savez(run/'candidate_000/candidate.npz',**dict(trajectory,initial_state=np.zeros(4)))
    elif mismatch == 'model_hash':
        np.savez(run/'candidate_000/candidate.npz',**dict(trajectory,model_hash='different_model'))
    else:
        path = run/'manifest.json'
        manifest = read_json(path)
        if mismatch == 'command':
            manifest['command'][-1] = str(public.with_name('other.json'))
        else:
            manifest['source_hash'] = 'other_planner'
        atomic_json(path,manifest)
    with pytest.raises(ValueError,match='different request|differs from its registered public request'):
        _application_trajectory_evidence(stage,runtime,public,planning_file=planning,source='planner')
