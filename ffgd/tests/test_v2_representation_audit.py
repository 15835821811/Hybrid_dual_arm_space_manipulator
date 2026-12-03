"""Software parameterization checks; the public H1 estimator is explicitly stubbed."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from ffgd.orchestration import atomic_json
from ffgd.v2 import spec_training as training
from ffgd.v2 import task_condition
from ffgd.v2.history import digest, read_json


@pytest.fixture
def representation(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    root = tmp_path/'SOFTWARE_ONLY'
    output = root/'artifacts'
    datasets = output/'datasets'
    datasets.mkdir(parents=True)
    labels = datasets/'training/prior.npz'
    labels.parent.mkdir()
    labels.write_bytes(b'SOFTWARE_DATASET_IDENTITY_ONLY')
    policy = dict(strategy='H1', default_quantization_rad=.005, estimator_settings={})
    manifest = dict(condition_schema=task_condition.TASK_CONDITION_HYBRID,
                    free_coordinate_schema='physical_position_v1', hint_parameters=policy,
                    data_hash=digest(labels), accepted=8)
    training_manifest = labels.parent/'dataset_manifest.json'
    atomic_json(training_manifest, manifest)
    atomic_json(datasets/'manifest.json', dict(manifest, training_manifest=str(training_manifest),
                                              training_manifest_sha256=digest(training_manifest)))
    problem = root/'public/problem.json'
    atomic_json(problem, dict(scope='SOFTWARE_ONLY', initial=dict(snapshot_file='initial_state.npz')))
    (problem.parent/'initial_state.npz').write_bytes(b'SOFTWARE_INITIAL_IDENTITY_ONLY')
    atomic_json(datasets/'loader_test.json', dict(dataset_sha256=manifest['data_hash'],
                                                batches=dict(TRAIN=dict(problem=str(problem)))))
    mean = np.linspace(-.02, .02, 323)
    scale = np.linspace(.003, .2, 323)
    scale[0] = 1e-8
    np.savez(datasets/'normalization.npz', mean=mean, scale=scale, train_rows=np.arange(6))
    atomic_json(datasets/'quality_report.json', dict(dataset_sha256=manifest['data_hash'],
        normalization_fit_split='TRAIN', normalization_fit_rows=6,
        normalizer_sha256=digest(datasets/'normalization.npz')))
    q0 = np.linspace(-.3, .3, 17)
    robot = SimpleNamespace(Bplus=np.eye(17), qpos_ids=np.arange(17), dof_ids=np.arange(17),
                            restore=lambda _:SimpleNamespace(qpos=q0.copy(), qvel=np.zeros(17)))
    task = SimpleNamespace(duration=7., reference_start=None, terminal_policy='zero_derivatives', nominal_joint_goal=None)
    monkeypatch.setattr(training, 'load_problem', lambda _: (robot, object(), task, {}))
    estimates = []
    def estimate(*_):
        estimates.append(True)
        return dict(scope='SOFTWARE_ESTIMATOR_STUB', chosen=dict(goal=(q0+.15).tolist(), joint_clearance_rad=.1,
                         tips=[dict(position_error_m=.003, rotation_error_rad=.01)]))
    monkeypatch.setattr(task_condition, 'estimate_task_hint', estimate)
    work = SimpleNamespace(root=root, output=output)
    return work, datasets, estimates


def test_full_normalized_jacobian_mask_and_absence_use_public_entry(representation):
    work, _, estimates = representation
    result = training.verify_residual_space(work)
    report = read_json(result['outputs'][0])
    assert estimates == [True]
    assert report['scope'] == 'MATHEMATICAL_PARAMETERIZATION_AND_PUBLIC_HINT_BINDING'
    assert report['physical_validation'] == report['training'] == 'NOT_RUN'
    assert report['normalization']['fit_rows'] == 6
    assert report['normalization']['minimum_scale'] == 1e-8
    assert report['normalized_jacobian']['shape'] == [408, 323]
    assert report['normalized_jacobian']['maximum_absolute_error'] < 1e-13
    assert set(report['normalized_jacobian']['finite_differences']) == {'full', 'interior', 'terminal'}
    assert report['hint_binding']['public_hint_available']
    assert report['hint_binding']['masked_token_absent']
    assert report['hint_binding']['masked_reference_unchanged']
    assert report['hint_binding']['missing_estimate_constant_q0']
    assert report['hint_binding']['missing_estimate_scope'] == 'SOFTWARE_BRANCH_ESTIMATE_NONE'
    # Restart uses the same public receipt without a second H1 computation.
    reference = result['outputs'][1]
    original = digest(reference)
    training.verify_residual_space(work)
    assert estimates == [True] and digest(reference) == original


def test_normalizer_bytes_must_match_t25_receipt(representation):
    work, datasets, estimates = representation
    with (datasets/'normalization.npz').open('ab') as stream:
        stream.write(b'tampered')
    with pytest.raises(ValueError, match='Digest mismatch'):
        training.verify_residual_space(work)
    assert not estimates


@pytest.mark.parametrize('malformation', ['zero_scale', 'nonfinite_mean', 'wrong_dimension', 'duplicate_train_rows'])
def test_invalid_normalizer_rejected_before_hint(representation, malformation):
    work, datasets, estimates = representation
    normalizer = datasets/'normalization.npz'
    with np.load(normalizer) as saved:
        arrays = {key:saved[key].copy() for key in saved.files}
    if malformation == 'zero_scale':
        arrays['scale'][1] = 0.
    elif malformation == 'nonfinite_mean':
        arrays['mean'][1] = np.nan
    elif malformation == 'wrong_dimension':
        arrays['scale'] = arrays['scale'][:-1]
    else:
        arrays['train_rows'][1] = arrays['train_rows'][0]
    np.savez(normalizer, **arrays)
    quality = read_json(datasets/'quality_report.json')
    atomic_json(datasets/'quality_report.json', dict(quality, normalizer_sha256=digest(normalizer)))
    with pytest.raises(ValueError, match='Invalid TRAIN normalization'):
        training.verify_residual_space(work)
    assert not estimates


def test_public_reference_cache_rejects_initial_state_change(representation):
    work, _, estimates = representation
    training.verify_residual_space(work)
    (work.root/'public/initial_state.npz').write_bytes(b'CHANGED_SOFTWARE_INITIAL_STATE')
    with pytest.raises(ValueError, match='Digest mismatch'):
        training.verify_residual_space(work)
    assert estimates == [True]


def test_registration_binds_audit_without_changing_matched_training(representation, monkeypatch):
    work, _, _ = representation
    training.verify_residual_space(work)
    protocol = dict(schema='ffgd_training_protocol_v2', preset='configs/preset.json', initialization_seed=17,
                    role_normalization=True, family_uniform=True, ablation_updates=6500, ablation_wall_seconds=3600,
                    hint_dropout=.3, full_updates=13000, full_wall_seconds=7200)
    atomic_json(work.root/'configs/ffgd/v2/training.json', protocol)
    atomic_json(work.root/'configs/preset.json', dict(model=dict(max_free=323), batch=64))
    def subset(_, full, loader, destination):
        destination.mkdir()
        labels = destination/'prior.npz'
        labels.write_bytes(b'SOFTWARE_MATCHED_SUBSET_ONLY')
        value = dict(full, data_hash=digest(labels), accepted=6)
        atomic_json(destination/'dataset_manifest.json', value)
        return value
    monkeypatch.setattr(training, '_dataset_subset', subset)
    result = training.register_training(work)
    contract = read_json(result['outputs'][0])
    models = contract['variants']
    for key in ('dataset', 'seed', 'updates', 'max_wall_seconds', 'model', 'batch', 'v2_family_uniform', 'v2_role_normalization'):
        assert models['M1'][key] == models['M2'][key] == models['M3'][key]
    assert [models[name]['v2_hint_dropout'] for name in ('M1','M2','M3')] == [0., 0., .3]
    assert contract['representation_audit']['sha256'] == digest(work.output/'checkpoints/representation_audit.json')
    assert contract['hint_contract']['masking'] == 'TOKEN_ONLY_SHARED_REFERENCE_UNCHANGED'
    # Registration rechecks the exact audit inputs, not just its summary booleans.
    with (work.output/'datasets/normalization.npz').open('ab') as stream:
        stream.write(b'tampered')
    with pytest.raises(ValueError, match='Digest mismatch'):
        training.register_training(work)
