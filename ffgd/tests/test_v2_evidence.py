"""Regression checks for campaign evidence accounting."""
from importlib import import_module
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

from ffgd.orchestration import atomic_json
from ffgd.v2 import dataset


@pytest.mark.parametrize('codes', [(124,), (0xc0000005, 124), (0xc0000005, 0xc0000005)])
def test_process_failure_audit_requires_original_attempts_and_terminal_records(tmp_path, codes):
    from ffgd.v2.spec_test96 import _audit_process_failures

    folder, runtime = tmp_path/'method', tmp_path/'runtime'
    command = ['-m', 'ffgd.cli', 'benchmark', '--config', str(folder/'benchmark.json')]
    attempts = []
    for index, code in enumerate(codes, start=1):
        attempt = dict(run=None, status='PROCESS_TIMEOUT' if code == 124 else 'INCOMPLETE_RUN',
                       exit_code=code, elapsed_seconds=12.5)
        atomic_json(folder/f'attempt_{index}.json', attempt)
        atomic_json(runtime/f'attempt_{index}'/'terminal_failure.json',
                    dict(command=['python', *command], outcome=attempt))
        attempts.append(attempt)
    reason = 'PROCESS_TIMEOUT' if codes[-1] == 124 else 'NATIVE_PROCESS_FAILED'
    group = dict(runtime_attempts=attempts, unit_wall_seconds=12.5*len(codes), records=[dict(status=reason)])
    _audit_process_failures(folder, group, runtime, command)
    last = runtime/f'attempt_{len(codes)}'/'terminal_failure.json'
    atomic_json(last, dict(command=['python', *command], outcome=dict(attempts[-1], exit_code=0)))
    with pytest.raises(ValueError, match='original CLI receipt'):
        _audit_process_failures(folder, group, runtime, command)
    last.unlink()
    with pytest.raises(FileNotFoundError):
        _audit_process_failures(folder, group, runtime, command)


@pytest.mark.parametrize('missing', ['bare', 'post'])
def test_paired_initializer_audit_requires_files_recorded_as_generated(tmp_path, missing):
    from ffgd.v2.spec_test96 import _audit_initial_pairs

    bare, post = tmp_path/'bare', tmp_path/'post'
    values = np.arange(6, dtype=np.float64)
    atomic_json(bare/'candidate_000/candidate.json', dict(sampled=True, status='REJECTED'))
    atomic_json(post/'candidate_000/candidate.json',
                dict(sampled=False, status='INCOMPLETE_BUDGET', initial_hash=sha256(values.tobytes()).hexdigest()))
    bare_file = bare/'candidate_000/candidate.npz'
    post_file = post/'candidate_000/initial_free.npy'
    np.savez_compressed(bare_file, free=values)
    np.save(post_file, values)
    case = dict(id='software_fixture', arms=dict(
        B3=dict(run=str(bare), records=[dict(seed=1, status='REJECTED')]),
        B4=dict(run=str(post), records=[dict(seed=1, status='INCOMPLETE_BUDGET')]),
    ))
    assert _audit_initial_pairs(case) == (1, [])
    (bare_file if missing == 'bare' else post_file).unlink()
    with pytest.raises(FileNotFoundError):
        _audit_initial_pairs(case)


def test_paired_initializer_audit_retains_early_failure_reason(tmp_path):
    from ffgd.v2.spec_test96 import _audit_initial_pairs

    post = tmp_path/'post'
    atomic_json(post/'candidate_000/candidate.json', dict(sampled=False, status='NOT_RUN_BUDGET_EXHAUSTED'))
    case = dict(id='software_fixture', arms=dict(
        B3=dict(run=None, records=[dict(seed=1, status='PROCESS_TIMEOUT')]),
        B4=dict(run=str(post), records=[dict(seed=1, status='NOT_RUN_BUDGET_EXHAUSTED')]),
    ))
    matches, unavailable = _audit_initial_pairs(case)
    assert matches == 0 and len(unavailable) == 1
    assert unavailable[0]['bare_status'] == 'PROCESS_TIMEOUT'
    assert unavailable[0]['post_status'] == 'NOT_RUN_BUDGET_EXHAUSTED'
    assert not unavailable[0]['bare_sampled'] and not unavailable[0]['post_initialized']


@pytest.fixture
def test96(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / 'scripts'))
    return import_module('ffgd_v2_test96')


@pytest.mark.parametrize(
    'trace,steps,execution_status,replay_status',
    [
        ('execution_partial.npz', 40, 'INCOMPLETE_BUDGET', 'REPLAY_PARTIAL_MATCH'),
        ('execution.npz', 40, 'EXECUTION_FAILED', 'REPLAY_PARTIAL_MATCH'),
        ('execution.npz', 100, 'EXECUTION_FAILED', 'REPLAY_VALID'),
    ],
)
def test_replay_evidence_separates_trace_length_from_execution_acceptance(
    test96, monkeypatch, tmp_path, trace, steps, execution_status, replay_status,
):
    native, replay = tmp_path / 'native', tmp_path / 'replay'
    native.mkdir()
    replay.mkdir()
    (native / trace).write_bytes(b'recorded-input fixture')
    atomic_json(native / 'result.json', {
        'passed': False,
        'execution': {'planned_steps': 100, 'actual_steps': steps, 'status': 'RECORDED'},
        'acceptance': {'status': execution_status},
    })
    atomic_json(native / 'acceptance.json', {'status': execution_status})
    atomic_json(replay / 'result.json', {'passed': True, 'source_file': trace})
    called = []

    def invoke(_folder, _name, command, *args, cwd):
        called.append(command)
        return {'run': str(native if command == 'execute' else replay)}

    monkeypatch.setattr(test96, 'invoke_cli', invoke)
    stage = {'selection': 0, 'run': str(tmp_path / 'plan')}
    folder = tmp_path / 'closed_loop'
    with pytest.raises(ValueError,match='lacks its consumed trace digest'):
        test96._execute_and_replay(folder,stage,tmp_path/'config.json',tmp_path)
    observed = test96._execute_and_replay(folder, stage, tmp_path / 'config.json', tmp_path,
                                         allow_legacy_replay_without_digest=True)
    assert observed['execution_status'] == execution_status
    assert observed['execution_steps'] == steps
    assert observed['replay_status'] == replay_status
    assert 'source_sha256' not in observed['replay_report']
    assert test96._execute_and_replay(folder, stage, tmp_path / 'config.json', tmp_path,
                                      allow_legacy_replay_without_digest=True) == observed
    with pytest.raises(ValueError,match='lacks its consumed trace digest'):
        test96._execute_and_replay(folder,stage,tmp_path/'config.json',tmp_path)
    assert called == ['execute', 'replay']


def test_approximate_pose_preserves_candidate_denominator(test96):
    cases = [(20., 3.5), (21., 2.), (1., 4.), (22., 5.), (1., None)]
    records = [{'terminal_position_mm': p, 'terminal_rotation_deg': r, 'status': 'REJECTED'} for p, r in cases]
    observed = test96._terminal_coverage(records, {'near_position_mm': 20., 'near_rotation_deg': 3.5})
    assert observed['candidates'] == 5
    assert observed['near'] == 1
    assert observed['rate'] == .2
    assert observed['outcomes'] == {
        'near': 1, 'position_only': 1, 'orientation_only': 1, 'position_and_orientation': 1, 'unmeasured_pose': 1,
    }


@pytest.mark.parametrize('kept,attempts', [(1,1), (0,2), (0,3)])
def test_world_task_reserves_preserve_stratum_and_keep_attempt_receipts(monkeypatch, tmp_path, kept, attempts):
    primary = dict(id='val_002', index=2, split='VAL', profile='short_tight', detour=True)
    configured = {'uncertified_task_reserves': 2}
    observed = []

    def generate(slot):
        outcome = kept if not observed else (1 if attempts == 2 and len(observed) == 1 else 0)
        observed.append(slot)
        receipt = tmp_path / f'{slot["id"]}.json'
        atomic_json(receipt, {'kept':outcome})
        return str(receipt)

    monkeypatch.setattr(dataset,'_POOL',{'config':configured})
    monkeypatch.setattr(dataset,'generate_family',generate)
    reports = dataset._generate_slot(primary)
    assert len(reports) == attempts and all(Path(receipt).is_file() for receipt in reports)
    assert observed[0] == primary
    for index, row in enumerate(observed[1:], 1):
        assert row == dict(primary,id=f'val_002_reserve{index}',reserve=index,primary_id='val_002')
        assert dataset._slot_seed_suffix(row) == [index]


def test_research_reference_differs_from_evidence_for_an_advantage(test96):
    paper = import_module('ffgd_v2_paper')
    effects = {
        'B4_minus_B2': dict(difference=.12, ci95=[.02, .22], holm_p_value=.09, practical_candidate_difference=.10),
        'B5_minus_B4': dict(difference=-.01, ci95=[-.03, .03], holm_p_value=.9, practical_candidate_difference=.10,
                            better_tasks=2, worse_tasks=3, tied_tasks=5),
        'B5_minus_B2': dict(difference=.11, ci95=[.01, .20], holm_p_value=.04),
    }
    guided = dict(candidate_passes=20, candidates=30, tasks_passed=8, tasks=10,
                  nonstraight_candidates=dict(strict_pass=9, total=15, failure_entries={'geometry':6}),
                  failure_entries={'geometry':10}, failed_task_candidate_failure_entries={'geometry':6})
    methods = {'B3':{'candidates':30, 'approximate_pose':{'near':15, 'outcomes':{'position_only':15}}},
               'B5':guided}
    quality = {'B5_minus_B2_paired_selected':{'tasks':0,'metrics':{}}}
    config = dict(research_targets=dict(bare_approximate_pose_rate=.60, strict_candidate_rate=.80,
                                        task_any_strict_rate=.95, nonstraight_candidate_rate=.70))
    targets = test96._research_targets(methods, effects, quality, config)
    text = paper._conclusion_text(dict(primary_paired_contrasts=effects, research_targets=targets, methods=methods))
    assert targets['B4_minus_B2']['status'] == 'MET'
    assert 'advantage for the learned prior unresolved' in text
    assert 'evidence of a planning acceptance gain for the complete method' in text
    assert 'position only (15)' in text and 'geometry (10)' in text
