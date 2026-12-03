"""Check that missing early learned evidence does not suppress later seed pairing."""
from importlib import import_module
from pathlib import Path

import pytest

from ffgd.orchestration import atomic_json
from ffgd.v2.spec_test96 import _audit_sampling_pairs


def test_later_seed_remains_paired_after_network_start_failure(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]/'scripts'))
    paired_initializers = import_module('ffgd_v2_guidance_ablation').paired_initializers
    seeds, nodes = [123, 321], [999, 552, 0]
    case = dict(id='pairing-test', arms={})
    for name in ('B3', 'B4', 'B5'):
        run = tmp_path/name
        atomic_json(run/'planning_manifest.json', dict(checkpoint=dict(sha256='frozen')))
        summaries = []
        for index, seed in enumerate(seeds):
            missing = index == 0 and name == 'B4'
            noise, times = (None, None) if missing else (f'noise-{seed}', nodes)
            outcome = 'FAILED_NUMERICAL' if missing else 'REJECTED'
            calls = 0 if missing else len(nodes)
            raw = dict(index=index, seed=seed, status=outcome, observed_network_calls=calls,
                       initial_noise_hash=noise, ddim_noise_levels=times)
            atomic_json(run/f'candidate_{index:03d}'/'candidate.json', raw)
            summaries.append(dict(candidate_index=index, seed=seed, status=outcome, network_calls=calls,
                                  initial_noise_hash=noise, noise_levels=times))
        case['arms'][name] = dict(run=str(run), records=summaries)

    matches, unavailable = _audit_sampling_pairs(case, seeds, nodes, 'frozen')
    assert matches == dict(initial_noise_hash=1, ddim_noise_levels=1)
    assert len(unavailable) == 1 and unavailable[0]['seed'] == seeds[0]
    assert unavailable[0]['missing'] == dict(initial_noise_hash=['B4'], ddim_noise_levels=['B4'])
    assert unavailable[0]['methods']['B4'] == dict(status='FAILED_NUMERICAL', network_calls=0)
    case['arms']['B4']['records'][1]['initial_noise_hash'] = 'changed-later-seed'
    with pytest.raises(ValueError, match='paired initial_noise_hash'):
        paired_initializers(case['arms'], 'B3', 'B4')
    with pytest.raises(ValueError, match='differs from the original candidate'):
        _audit_sampling_pairs(case, seeds, nodes, 'frozen')
