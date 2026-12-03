"""Software-only T25 seal and cached-certificate identity regression."""
from copy import deepcopy

import numpy as np
import pytest

from ffgd.contracts import Candidate, PoseConstraint, Snapshot, TaskSpec
from ffgd.orchestration import atomic_json
from ffgd.validation import input_identity
from ffgd.v2 import spec_dataset as dataset
from ffgd.v2.history import digest, read_json


@pytest.fixture
def sealed(tmp_path):
    output = tmp_path/'SOFTWARE_ONLY'
    contract = dict(profile_sha256='software-profile', source_sha256={'../validation.py':'software-validator'})
    atomic_json(output/'protocol.json', dict(immutable_inputs=contract))
    generation = dict(contract, protocol_sha256=digest(output/'protocol.json'))
    failure = output/'families/failed/family.json'
    atomic_json(failure, dict(kept=0, contract=generation, reason='SOFTWARE_NO_CERTIFIED_WITNESS'))
    atomic_json(output/'quality_audit.json', dict(scope='SOFTWARE_ONLY', split_completed=dict(TRAIN=1, VAL=1)))
    manifest = dict(contract=generation, quality_audit_sha256=digest(output/'quality_audit.json'),
                    failed_family_receipts=[dict(path=str(failure), sha256=digest(failure))])
    return output, manifest, contract


def test_sealed_dataset_inputs_verify_without_rewriting(sealed):
    output, manifest, contract = sealed
    before = {path:(digest(path), path.stat().st_mtime_ns) for path in output.rglob('*.json')}
    assert dataset._verify_dataset_audit_inputs(output, manifest, contract) == manifest['contract']
    assert before == {path:(digest(path), path.stat().st_mtime_ns) for path in before}


@pytest.mark.parametrize('changed', ['profile', 'validator', 'manifest', 'quality', 'failed_receipt'])
def test_changed_frozen_or_failed_inputs_rejected(sealed, changed):
    output, manifest, contract = sealed
    if changed == 'profile':
        contract = dict(contract, profile_sha256='different-profile')
    elif changed == 'validator':
        contract = dict(contract, source_sha256={'../validation.py':'different-validator'})
    elif changed == 'manifest':
        manifest = deepcopy(manifest)
        manifest['contract']['protocol_sha256'] = 'different-protocol'
    elif changed == 'quality':
        atomic_json(output/'quality_audit.json', dict(scope='CHANGED_SOFTWARE_ONLY'))
    else:
        atomic_json(output/'families/failed/family.json', dict(kept=0, reason='CHANGED_REASON'))
    with pytest.raises(ValueError):
        dataset._verify_dataset_audit_inputs(output, manifest, contract)


@pytest.fixture
def cached(sealed, monkeypatch):
    output, manifest, _ = sealed
    contract = manifest['contract']
    family_id = 'software_train_0000'
    file = output/f'families/{family_id}/family.json'
    family = dict(slot=dict(id=family_id), contract=contract, public_problem_sha256='software-problem',
                  public_initial_sha256='software-initial', dataset_sha256='software-learning-views')
    atomic_json(file, family)
    snapshot = Snapshot('software-model', 1, np.arange(8.))
    task = TaskSpec(7., (PoseConstraint(7., 0, np.zeros(3), np.eye(3)),))
    control = np.zeros((24, 17))
    seed = 19
    candidate = Candidate(control, task.duration, seed)
    monkeypatch.setattr(dataset, 'load_problem', lambda _: (None, snapshot, task, {}))
    monkeypatch.setattr(dataset, '_load_arrays', lambda _: dict(control=control[None]))
    monkeypatch.setattr(dataset, 'validate', lambda *_:pytest.fail('Cached native validation must not rerun'))
    receipt = output/f'native_audit_records/{family_id}_00.json'
    identity = dict(family=family_id, family_sha256=digest(file), index=0, seed=seed)
    certificate = dict(status='PLAN_VALID', input_hash=input_identity(candidate, snapshot, task),
                       input_unchanged=True, output_candidate_hash=candidate.identity)
    atomic_json(receipt, dict(identity=identity, certificate=certificate))
    args = (output, file, family_id, 0, seed, {}, contract)
    return args, receipt, snapshot, task, candidate


def test_legacy_cache_recomputed_identity_reuses_original_bytes(cached):
    args, receipt, _, _, _ = cached
    before = digest(receipt), receipt.stat().st_mtime_ns
    returned, row = dataset._native_audit_record(*args)
    assert returned == receipt and row['certificate']['status'] == 'PLAN_VALID'
    assert before == (digest(receipt), receipt.stat().st_mtime_ns)
    assert set(row['identity']) == {'family', 'family_sha256', 'index', 'seed'}


@pytest.mark.parametrize('changed', ['input_hash', 'output_candidate_hash', 'input_unchanged', 'profile_identity'])
def test_changed_cache_certificate_or_identity_rejected(cached, changed):
    args, receipt, _, _, _ = cached
    row = read_json(receipt)
    if changed == 'profile_identity':
        row['identity']['profile_sha256'] = 'not-frozen-profile'
    else:
        row['certificate'][changed] = False if changed == 'input_unchanged' else 'different-input'
    atomic_json(receipt, row)
    with pytest.raises(ValueError):
        dataset._native_audit_record(*args)


def test_legacy_cache_rejects_changed_actual_snapshot(cached, monkeypatch):
    args, _, snapshot, task, _ = cached
    changed = Snapshot(snapshot.model_hash, snapshot.mask, snapshot.state+1.)
    monkeypatch.setattr(dataset, 'load_problem', lambda _: (None, changed, task, {}))
    with pytest.raises(ValueError, match='public candidate inputs'):
        dataset._native_audit_record(*args)


@pytest.mark.parametrize('status', ['REJECTED', 'INCOMPLETE_VALIDATION'])
def test_cache_preserves_legal_negative_certificate(cached, status):
    args, receipt, _, _, _ = cached
    row = read_json(receipt)
    row['certificate']['status'] = status
    if status == 'INCOMPLETE_VALIDATION':
        row['certificate'].pop('output_candidate_hash')
    atomic_json(receipt, row)
    before = digest(receipt)
    _, audited = dataset._native_audit_record(*args)
    assert audited['certificate']['status'] == status and digest(receipt) == before


def test_new_cache_binds_profile_validator_and_public_candidate(cached, monkeypatch):
    args, receipt, snapshot, task, candidate = cached
    certificate = read_json(receipt)['certificate']
    # Remove only this disposable software fixture to exercise first publication.
    receipt.unlink()
    calls = []
    def validate(actual, actual_snapshot, actual_task, *_):
        calls.append(input_identity(actual, actual_snapshot, actual_task))
        return certificate
    monkeypatch.setattr(dataset, 'validate', validate)
    monkeypatch.setattr(dataset, 'task_codec', lambda *_, **__:None)
    monkeypatch.setattr(dataset, 'DifferentiableTree', lambda _:None)
    monkeypatch.setattr(dataset, 'Propagator', lambda *_:None)
    monkeypatch.setattr(dataset, 'Geometry', lambda _:None)
    _, row = dataset._native_audit_record(*args)
    assert calls == [input_identity(candidate, snapshot, task)]
    assert row['identity']['profile_sha256'] == args[-1]['profile_sha256']
    assert row['identity']['validator_sha256'] == args[-1]['source_sha256']['../validation.py']
    assert row['identity']['input_hash'] == certificate['input_hash']
    assert row['identity']['candidate_hash'] == candidate.identity
    dataset._native_audit_record(*args)
    assert len(calls) == 1
