"""Verify that a Test96 resume cannot mix source versions across witnesses."""
from importlib import import_module
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ffgd.orchestration import atomic_json
from ffgd.contracts import Candidate, PoseConstraint, Snapshot, TaskSpec
from ffgd.validation import input_identity
from ffgd.v2 import spec_test96
from ffgd.v2.history import digest, read_json


def test_test96_resume_checks_active_generator_before_reusing_witnesses(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]/'scripts'))
    runner = import_module('ffgd_v2_test96')
    output = tmp_path/'campaign'
    directory = output/'benchmarks/test96'
    freeze_file = output/'ablations/freeze_manifest.json'
    profile = tmp_path/'profile.json'
    definitions = tmp_path/'families.json'
    for file in (freeze_file, profile, definitions, output/'diagnostics/hint16/manifest.json',
                 tmp_path/'history/frozen_v1/holdout_manifest.json'):
        atomic_json(file, {})
    atomic_json(output/'datasets/task_family_smoke/manifest.json', dict(families=[]))
    for name in spec_test96._TEST96_GENERATOR_SOURCES:
        source = tmp_path/name
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(b'registered generator bytes\n')
    frozen = dict(head_sha256='frozen-planner', weights_sha256='checkpoint', inference={})
    config = dict(candidate_seeds=[1, 2, 3], physical_budget={}, seed=1)
    work = SimpleNamespace(root=tmp_path, output=output, progress=lambda _: None,
                           config=dict(history=dict(test24='history'), dataset_config=definitions.name))
    monkeypatch.setattr(spec_test96, '_study', lambda _work: (
        directory, config, freeze_file, frozen, dict(profile=profile, budget={}), None, None))
    monkeypatch.setattr(spec_test96, '_dataset_files', lambda _path: (dict(data_hash='dataset'), None))
    monkeypatch.setattr(spec_test96, '_exclude_holdout', lambda _path: [np.zeros(17)])
    monkeypatch.setattr(runner, '_training_start_positions', lambda _: np.zeros((1, 17)))
    reached_witnesses = []

    def stop_at_witnesses(*_args):
        reached_witnesses.append(True)
        raise RuntimeError('stand-in for a freeze interrupted before witness completion')

    monkeypatch.setattr(runner, 'freeze_test96', stop_at_witnesses)
    with pytest.raises(RuntimeError, match='freeze interrupted'):
        spec_test96.freeze_suite(work)
    protocol = directory/'frozen/protocol.json'
    original = digest(protocol)
    identity = read_json(protocol)['inputs']
    active_generator = tmp_path/'ffgd/v2/family_modes.py'
    assert identity['code_sha256'] == 'frozen-planner'
    assert identity['generator_source_sha256']['ffgd/v2/family_modes.py'] == digest(active_generator)
    active_generator.write_bytes(b'changed active generator bytes\n')
    with pytest.raises(ValueError, match='Existing input receipt differs'):
        spec_test96.freeze_suite(work)
    assert reached_witnesses == [True]
    assert digest(protocol) == original


def test_test96_witness_receipt_cannot_be_replaced_after_freeze(tmp_path):
    public=tmp_path/'case/public/problem.json'
    atomic_json(public,dict(scope='SOFTWARE_WITNESS_IDENTITY_TEST'))
    private=public.parent.parent/'offline'
    private.mkdir()
    receipt,archive=private/'anchor.json',private/'anchor.npz'
    candidate=Candidate(np.zeros((24,17)),8.,0)
    snapshot=Snapshot('software-snapshot',1,np.zeros(3))
    task=TaskSpec(8.,(PoseConstraint(8.,0,np.zeros(3),np.eye(3)),))
    np.savez(archive,control=candidate.control)
    row=dict(id='case',sha256=digest(public),initial_state_sha256='public-initial-hash')
    data=dict(anchor_sha256=digest(archive),public_sha256=row['sha256'],state_sha256=row['initial_state_sha256'],
              validation=dict(status='PLAN_VALID',input_unchanged=True,gates=dict(physics=True),
                              input_hash=input_identity(candidate,snapshot,task),output_candidate_hash=candidate.identity))
    atomic_json(receipt,data)
    identity=spec_test96._test96_witness_identity(public,row,snapshot,task)
    assert identity == dict(task='case',private_identity_sha256=digest(receipt),anchor_sha256=digest(archive))
    atomic_json(receipt,dict(data,added_after_freeze=True))
    with pytest.raises(ValueError,match='original frozen identity'):
        spec_test96._test96_witness_identity(public,row,snapshot,task,expected=identity)
