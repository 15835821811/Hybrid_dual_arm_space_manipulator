"""Two-update CPU software fixture. Not real prior or learning-benefit evidence."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
import torch
import ffgd.training as training
from ffgd.robot import Robot
from ffgd.orchestration import atomic_json
from ffgd.model_io import file_hash


@pytest.fixture
def training_fixture(tmp_path):
    torch.set_num_threads(1);r=Robot();root=tmp_path/'fixture';root.mkdir()
    rng=np.random.default_rng(1);z=rng.normal(size=(8,23));tokens=rng.normal(size=(8,3,32)).astype('float32')
    np.savez_compressed(root/'prior.npz',z=z,tokens=tokens,padding=np.zeros((8,3),bool),is_train=np.array([1,1,1,1,0,0,0,0],bool),group=np.repeat(np.arange(4),2))
    atomic_json(root/'dataset_manifest.json',dict(accepted=8,source_kind='SOFTWARE_FIXTURE',model_hash=r.model_hash,data_hash=file_hash(root/'prior.npz')))
    config=dict(scope='SOFTWARE_TEST',seed=55,device='cpu',dataset=str(root),minimum_dataset_size=8,
                model=dict(max_free=30,condition_dim=32,hidden=16,layers=1,heads=2),batch_size=2,
                updates=2,learning_rate=2e-4,weight_decay=.01,ema_decay=.9,log_every=1,validate_every=1)
    return config,z


def test_training_rng_optimizer_resume_exact(tmp_path,monkeypatch,training_fixture):
    config,z=training_fixture
    complete=tmp_path/'complete';complete.mkdir();training.train(complete,config)
    interrupted=tmp_path/'interrupted';interrupted.mkdir();calls=0
    def interrupt():
        nonlocal calls
        calls+=1
        if calls==2:raise RuntimeError('TEST_INTERRUPTION')
    monkeypatch.setattr(training,'check_budget',interrupt)
    with pytest.raises(RuntimeError,match='TEST_INTERRUPTION'):training.train(interrupted,config)
    monkeypatch.setattr(training,'check_budget',lambda:None)
    resumed=tmp_path/'resumed';resumed.mkdir();training.train(resumed,config,str(interrupted/'interrupted.pt'))
    a=torch.load(complete/'last.pt',weights_only=False);b=torch.load(resumed/'last.pt',weights_only=False)
    assert a['update']==b['update']==2
    for key in ('model','ema'):
        for name in a[key]:torch.testing.assert_close(a[key][name],b[key][name],atol=0,rtol=0)
    np.testing.assert_array_equal(a['mean'],z[:4].mean(0))


@pytest.mark.parametrize('interruption', ['last_before_best', 'best_before_last'])
def test_final_validation_checkpoint_pair_survives_interruption(tmp_path, monkeypatch, training_fixture, interruption):
    config, _ = training_fixture
    config = dict(config, updates=1)
    complete = tmp_path/'complete'
    complete.mkdir()
    expected = training.train(complete, config)
    interrupted = tmp_path/'interrupted'
    interrupted.mkdir()
    save = training.save_checkpoint

    def interrupted_save(path, payload):
        if interruption == 'last_before_best' and path.name == 'best.pt':
            save(path.with_name('last.pt'), payload)
            raise RuntimeError('SIMULATED_CHECKPOINT_PAIR_INTERRUPTION')
        if interruption == 'best_before_last' and path.name == 'last.pt':
            raise RuntimeError('SIMULATED_CHECKPOINT_PAIR_INTERRUPTION')
        save(path, payload)

    monkeypatch.setattr(training, 'save_checkpoint', interrupted_save)
    with pytest.raises(RuntimeError, match='SIMULATED_CHECKPOINT_PAIR_INTERRUPTION'):
        training.train(interrupted, config)
    monkeypatch.setattr(training, 'save_checkpoint', save)
    restart = interrupted/('last.pt' if interruption == 'last_before_best' else 'interrupted.pt')
    observed = training.train(interrupted, config, resume=restart)
    assert observed['updates'] == 1
    assert observed['best_val_v_mse'] == expected['best_val_v_mse']
    for name in ('best.pt', 'last.pt'):
        _, expected_state, expected_identity = training.load_model(complete/name)
        _, observed_state, observed_identity = training.load_model(interrupted/name)
        assert expected_identity['update'] == observed_identity['update'] == 1
        for kind in ('model', 'ema'):
            for key in expected_state[kind]:
                torch.testing.assert_close(expected_state[kind][key], observed_state[kind][key], rtol=0., atol=0.)


def _assert_exact_state(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0., atol=0.)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_exact_state(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right):
            _assert_exact_state(a, b)
    else:
        assert left == right


@pytest.mark.parametrize('boundary', ['temporary', 'pending', 'checkpoint', 'identity'])
@pytest.mark.parametrize('name,update', [('best', 1), ('last', 2)])
def test_hard_exit_at_checkpoint_publication_boundary_resumes_exactly(
        tmp_path, monkeypatch, training_fixture, boundary, name, update):
    from ffgd.v2.spec_training import _training_restart

    class HardExit(BaseException):
        """Bypass train's exception handler, just as process termination does."""

    # Other agents may edit unrelated sources while this software fixture runs.
    # Pin the provenance once so the comparison tests checkpoint state recovery.
    source_identity = training.source_hash()
    monkeypatch.setattr(training, 'source_hash', lambda: source_identity)
    config, _ = training_fixture
    complete, interrupted = tmp_path/'complete', tmp_path/'hard_exit'
    complete.mkdir()
    interrupted.mkdir()
    training.train(complete, config)
    target = interrupted/f'{name}.pt'
    save, publish, replace = training.torch.save, training.atomic_json, training.os.replace

    def cut_serialization(payload, stream):
        save(payload, stream)
        if boundary == 'temporary' and Path(stream.name) == target.with_suffix('.tmp') and payload['update'] == update:
            raise HardExit()

    def cut_receipt(path, payload):
        publish(path, payload)
        suffix = '.pending.json' if boundary == 'pending' else '.identity.json'
        if boundary in ('pending', 'identity') and path == target.with_suffix(suffix) and payload['update'] == update:
            raise HardExit()

    def cut_replacement(source, destination):
        replace(source, destination)
        if boundary == 'checkpoint' and destination == target:
            pending = json.loads(target.with_suffix('.pending.json').read_text(encoding='utf-8'))
            if pending['update'] == update:
                raise HardExit()

    with monkeypatch.context() as inject:
        inject.setattr(training.torch, 'save', cut_serialization)
        inject.setattr(training, 'atomic_json', cut_receipt)
        inject.setattr(training.os, 'replace', cut_replacement)
        with pytest.raises(HardExit):
            training.train(interrupted, config)
    assert not (interrupted/'interrupted.pt').exists()
    manifest = json.loads((Path(config['dataset'])/'dataset_manifest.json').read_text(encoding='utf-8'))
    restart = _training_restart(interrupted, config['updates'], manifest['data_hash'])
    training.train(interrupted, config, resume=restart)
    for checkpoint_name in ('best.pt', 'last.pt'):
        expected = torch.load(complete/checkpoint_name, weights_only=False)
        actual = torch.load(interrupted/checkpoint_name, weights_only=False)
        # Includes EMA/model parameters, Adam moments, all RNG states and scalers.
        _assert_exact_state(expected, actual)
        identity = json.loads((interrupted/checkpoint_name).with_suffix('.identity.json').read_text(encoding='utf-8'))
        assert identity['sha256'] == file_hash(interrupted/checkpoint_name)
        assert not (interrupted/checkpoint_name).with_suffix('.pending.json').exists()


def test_prepared_checkpoint_rejects_changed_bytes_without_relabeling_old_file(tmp_path):
    checkpoint = tmp_path/'last.pt'
    payload = dict(update=1, dataset_hash='software-fixture', parameter=torch.ones(2))
    training.save_checkpoint(checkpoint, payload)
    original = file_hash(checkpoint)
    identity = checkpoint.with_suffix('.identity.json')
    original_identity = identity.read_bytes()
    atomic_json(checkpoint.with_suffix('.pending.json'), dict(sha256='not-the-saved-file', update=2, dataset_hash='software-fixture'))
    checkpoint.with_suffix('.tmp').write_bytes(b'incomplete temporary checkpoint')
    with pytest.raises(ValueError, match='PREPARED_CHECKPOINT_BYTES_MISSING_OR_CHANGED'):
        training.recover_checkpoint(checkpoint)
    assert file_hash(checkpoint) == original and identity.read_bytes() == original_identity


def test_s3_import_refreshes_only_a_previously_cached_legacy_training_module():
    program = '''
import importlib
import ffgd.training as backend
legacy = backend.train
del backend.CHECKPOINT_PUBLICATION_VERSION
from ffgd.v2 import spec_training
assert backend.CHECKPOINT_PUBLICATION_VERSION == 2
assert spec_training.train is backend.train and backend.train is not legacy
assert callable(backend.recover_checkpoint)
current = backend.train
importlib.reload(spec_training)
assert backend.train is current and spec_training.train is current
'''
    result = subprocess.run([sys.executable, '-c', program], cwd=Path(__file__).resolve().parents[2],
                            capture_output=True, encoding='utf-8', errors='replace', timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
