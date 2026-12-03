"""Software receipt-integrity checks; fixtures never run a training update."""
import pytest
import torch

from ffgd.model import ConditionalDenoiser
from ffgd.orchestration import atomic_json
from ffgd.training import save_checkpoint
from ffgd.v2 import spec_training
from ffgd.v2.history import digest, read_json
from ffgd.v2.task_condition import TASK_CONDITION_HYBRID


@pytest.fixture
def cached_training(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    dataset, directory = tmp_path/'dataset', tmp_path/'training'
    dataset.mkdir()
    directory.mkdir()
    (dataset/'prior.npz').write_bytes(b'SOFTWARE_FIXTURE_ONLY; no training samples consumed')
    data_hash = digest(dataset/'prior.npz')
    manifest = dict(data_hash=data_hash, condition_schema=TASK_CONDITION_HYBRID)
    atomic_json(dataset/'dataset_manifest.json', manifest)
    config = dict(scope='SOFTWARE_FIXTURE_ONLY', dataset=str(dataset), updates=2,
                  model=dict(max_free=17, condition_dim=32, hidden=8, layers=1, heads=2))
    atomic_json(directory/'locked_training.json', config)
    model = ConditionalDenoiser(**config['model'])
    payload = dict(model_config=config['model'], model=model.state_dict(), ema=model.state_dict(),
                   update=2, best_val=1.25, training_config=config, dataset_hash=data_hash,
                   dataset_manifest=manifest, normalizer_split='TRAIN', source_hash='original-dirty-workspace-hash')
    for name in ('best.pt', 'last.pt'):
        save_checkpoint(directory/name, payload)
    for name in ('loss.jsonl', 'validation.jsonl'):
        (directory/name).write_text('{"scope":"SOFTWARE_FIXTURE_ONLY"}\n', encoding='utf-8')
    receipt = dict(passed=True, dataset_hash=data_hash, updates=2, model_config=config['model'], best_val_v_mse=1.25,
                   checkpoint=str(directory/'best.pt'), checkpoint_hash=digest(directory/'best.pt'),
                   latest_checkpoint=str(directory/'last.pt'), latest_checkpoint_hash=digest(directory/'last.pt'),
                   training_config_sha256=digest(directory/'locked_training.json'),
                   log_hashes={str(directory/name):digest(directory/name) for name in ('loss.jsonl', 'validation.jsonl')})
    atomic_json(directory/'receipt.json', receipt)

    def no_training(*args, **kwargs):
        raise AssertionError('A completed cached training run must never train again')

    monkeypatch.setattr(spec_training, 'train', no_training)
    return directory, config, data_hash


def test_completed_receipt_reuses_original_dirty_source_without_retraining(cached_training):
    directory, config, data_hash = cached_training
    before = {path: (digest(path), path.stat().st_mtime_ns) for path in directory.iterdir() if path.is_file()}
    expected = read_json(directory/'receipt.json')
    assert spec_training._validated_training(directory, config, data_hash) == expected
    assert before == {path: (digest(path), path.stat().st_mtime_ns) for path in directory.iterdir() if path.is_file()}


@pytest.mark.parametrize('damage', ['log_bytes', 'omitted_logs', 'receipt_verdict', 'receipt_best_value',
                                  'sidecar_hash', 'sidecar_update', 'sidecar_data', 'payload_config', 'last_update'])
def test_cached_receipt_rejects_changed_evidence_without_training(cached_training, damage):
    directory, config, data_hash = cached_training
    receipt = read_json(directory/'receipt.json')
    if damage == 'log_bytes':
        (directory/'validation.jsonl').write_text('changed evidence', encoding='utf-8')
    elif damage == 'omitted_logs':
        receipt['log_hashes'] = {}
    elif damage == 'receipt_verdict':
        receipt['passed'] = False
    elif damage == 'receipt_best_value':
        receipt['best_val_v_mse'] = .5
    elif damage.startswith('sidecar_'):
        path = directory/'best.identity.json'
        identity = read_json(path)
        field, value = {'sidecar_hash':('sha256','changed'), 'sidecar_update':('update',1),
                        'sidecar_data':('dataset_hash','another-dataset')}[damage]
        identity[field] = value
        atomic_json(path, identity)
    else:
        name = 'best.pt' if damage == 'payload_config' else 'last.pt'
        path = directory/name
        payload = torch.load(path, weights_only=False)
        if damage == 'payload_config':
            payload['training_config'] = dict(payload['training_config'], unexpected_setting=True)
        else:
            payload['update'] = 1
        save_checkpoint(path, payload)
        field = 'checkpoint_hash' if damage == 'payload_config' else 'latest_checkpoint_hash'
        receipt[field] = digest(path)
    atomic_json(directory/'receipt.json', receipt)
    with pytest.raises(ValueError):
        spec_training._validated_training(directory, config, data_hash)
