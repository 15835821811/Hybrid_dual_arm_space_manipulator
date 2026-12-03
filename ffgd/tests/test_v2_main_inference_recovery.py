"""T34 recovery software fixtures: no training, diffusion or physics is executed."""
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from ffgd.orchestration import atomic_json
from ffgd.v2 import spec_training as training
from ffgd.v2.campaign import BlockedWork
from ffgd.v2.history import digest, read_json


@pytest.fixture
def inference(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/'scripts'))
    import ffgd_v2_hint16
    import ffgd_verify_multimodal

    root = tmp_path/'software_only'
    output = root/'artifacts'
    checkpoints = output/'checkpoints'
    main = checkpoints/'main'
    main.mkdir(parents=True)
    checkpoint = main/'best.pt'
    checkpoint.write_bytes(b'COMPLETED_EMA_SOFTWARE_FIXTURE_NO_TRAINING')
    atomic_json(main/'receipt.json', {'fixture': True})
    atomic_json(checkpoints/'model_contract.json', dict(full_training={}, full_hint_dropout=.3, full_data_sha256='data'))
    decision = output/'ablations/conditions/decision.json'
    atomic_json(decision, dict(winner='M2', mode='world_only'))
    task = output/'datasets/task_family_smoke/family/public/problem.json'
    atomic_json(task, dict(initial={'snapshot_file': 'initial_state.npz'}, task={'duration': 1.}))
    task.with_name('initial_state.npz').write_bytes(b'PUBLIC_INITIAL_STATE_FIXTURE')
    atomic_json(task.parent.parent/'family.json', dict(kept=1))
    atomic_json(output/'datasets/task_family_smoke/manifest.json',
                dict(families=[dict(kept=1, path=str(task.parent.parent/'family.json'))]))
    atomic_json(root/'profile.json', {})
    preset = root/'configs/ffgd/unified/plan_joint_pair_alignment.json'
    atomic_json(preset, dict(profile='profile.json', budget=dict(max_wall_seconds=1.,
                sampling=dict(steps=32, guide_steps=12, task_metric=True, local_metric='task'))))
    work = SimpleNamespace(root=root, output=output, config=dict(max_process_retries=2,
        initial_budgets={'physical_optimization': {'gradient_evaluations': 12, 'local_metric_refreshes': 12,
                                                 'energy_evaluations': 36}}))
    weights = dict(checkpoint=str(checkpoint), checkpoint_hash=digest(checkpoint))
    monkeypatch.setattr(training, '_validated_training', lambda *args: weights)

    def snapshot(_root, smoke):
        smoke.mkdir(parents=True, exist_ok=True)
        return root, 'software-source'

    monkeypatch.setattr(ffgd_v2_hint16, '_planner_snapshot', snapshot)
    queue, calls = [], []
    smoke = checkpoints/'main_inference'

    def terminal(folder, index, kind='timeout', with_candidate=False):
        attempt = folder/'evaluation/runs'/task.parent.name/f'bare_attempt_{index}.json'
        identity = sha256(attempt.with_suffix('').relative_to(output).as_posix().encode()).hexdigest()[:20]
        runtime = output/'cli_runtime'/identity
        command = [sys.executable, '-m', 'ffgd.cli', 'plan', '--config',
                   str(folder/'evaluation/bare_plan.json'), '--task', str(task)]
        outcome = dict(run=None, status='PROCESS_TIMEOUT' if kind=='timeout' else 'INCOMPLETE_RUN',
                       exit_code=124 if kind=='timeout' else -1073741819, elapsed_seconds=.01)
        atomic_json(attempt, outcome)
        atomic_json(runtime/'terminal_failure.json', dict(command=command, outcome=outcome))
        if with_candidate:
            candidate = runtime/'runs/interrupted/candidate_000/candidate.npz'
            candidate.parent.mkdir(parents=True)
            candidate.write_bytes(b'PARTIAL_EXISTING_CANDIDATE_DO_NOT_RETRY')
        return outcome

    def invoke(group, name, *args, cwd, timeout, runtime):
        calls.append((group, name, runtime))
        kind = queue.pop(0)
        if kind == 'interrupt':
            raise KeyboardInterrupt('software interruption before terminal publication')
        folder = group.parent.parent.parent
        if kind in ('timeout', 'native'):
            return terminal(folder, int(name.rsplit('_', 1)[1]), kind)
        run = runtime/'runs/software_run'
        no_candidate = kind in ('budget', 'numerical', 'missing', 'resource_error')
        status = {'budget': 'NOT_RUN_BUDGET_EXHAUSTED', 'numerical': 'FAILED_NUMERICAL',
                  'missing': 'REJECTED', 'resource_error': 'INCOMPLETE_BUDGET'}.get(kind, 'REJECTED')
        row = dict(index=0, seed=667343, status=status, sampled=not no_candidate, validated=False,
                   observed_network_calls=32)
        if kind=='numerical':
            row['error'] = 'NONFINITE_SAMPLE'
        if kind=='resource_error':
            row['error'] = 'RESOURCE_MEMORY_BUDGET_EXHAUSTED'
        atomic_json(run/'manifest.json', dict(source_hash='software-source', wall_seconds=.01))
        atomic_json(run/'planning_manifest.json', dict(method='LEARNED_PRIOR_WITHOUT_GUIDANCE',
                    checkpoint={'sha256': digest(checkpoint)}, budget={'sampling': {'steps':32}}))
        atomic_json(run/'architecture_sentinel.json', dict(forbidden_calls=[], file_audit_enforced=True,
                                                          call_audit_backend='trace'))
        atomic_json(run/'planning_result.json', dict(records=[row], sampled=int(not no_candidate),
                    requested_candidates=1, valid=0, selected_index=None, wall_seconds=.01))
        atomic_json(run/'submitted_problem.json', read_json(task))
        if not no_candidate:
            candidate = run/'candidate_000/candidate.npz'
            candidate.parent.mkdir()
            free = np.zeros(323)
            if kind=='nonfinite':
                free[0] = np.nan
            np.savez(candidate, free=free, control=np.zeros((24,17)))
        return dict(run=str(run), status='NO_VALID_CANDIDATE', exit_code=0, elapsed_seconds=.01)

    monkeypatch.setattr(ffgd_verify_multimodal, 'invoke_cli', invoke)
    return SimpleNamespace(work=work, smoke=smoke, terminal=terminal, queue=queue, calls=calls,
                           checkpoint=checkpoint, preset=preset, main=main)


def test_old_terminal_cli_receipt_gets_isolated_retry_and_preserves_main_ema(inference):
    f = inference
    f.terminal(f.smoke, 1)
    old = f.smoke/'inference_failure.json'
    atomic_json(old, dict(old_failure=True))
    preserved = {p:(digest(p), p.stat().st_mtime_ns) for p in [old, f.checkpoint, f.main/'receipt.json']}
    f.queue.append('candidate')
    training.train_main_model(f.work)
    assert len(f.calls)==1 and 'retry_001' in str(f.calls[0][0])
    assert read_json(f.smoke/'inference_receipt.json')['status']=='RESOURCE_BLOCK_BEFORE_CANDIDATE'
    assert read_json(f.smoke/'retries/retry_001/inference_receipt.json')['status']=='FINITE_PUBLIC_CANDIDATE'
    assert preserved=={p:(digest(p),p.stat().st_mtime_ns) for p in preserved}
    training.train_main_model(f.work)
    assert len(f.calls)==1


@pytest.mark.parametrize('kind', ['budget', 'resource_error'])
def test_zero_sample_resource_run_does_not_fail_by_missing_npz(inference, kind):
    f=inference
    f.queue.extend([kind,'candidate'])
    training.train_main_model(f.work)
    assert len(f.calls)==2
    assert read_json(f.smoke/'inference_receipt.json')['status']=='RESOURCE_BLOCK_BEFORE_CANDIDATE'


def test_interrupted_retry_continues_same_revision_without_spending_another(inference):
    f=inference
    f.terminal(f.smoke,1)
    f.queue.extend(['interrupt','candidate'])
    with pytest.raises(KeyboardInterrupt):
        training.train_main_model(f.work)
    training.train_main_model(f.work)
    assert len(f.calls)==2 and f.calls[0]==f.calls[1]
    assert not (f.smoke/'retries/retry_002').exists()


def test_retry_budget_is_persistent_and_never_replays_exhausted_terminal_runs(inference):
    f=inference
    f.queue.extend(['timeout']*3)
    for _ in range(2):
        with pytest.raises(BlockedWork, match='exhausted the registered 2'):
            training.train_main_model(f.work)
    assert len(f.calls)==3
    assert not (f.smoke/'retries/retry_003').exists()


@pytest.mark.parametrize('kind', ['numerical','missing','nonfinite'])
def test_numerical_or_missing_candidate_contract_failure_is_not_retried(inference, kind):
    f=inference
    f.queue.append(kind)
    for _ in range(2):
        with pytest.raises(ValueError,match='terminal non-resource failure'):
            training.train_main_model(f.work)
    assert len(f.calls)==1 and not (f.smoke/'retries').exists()


def test_two_native_exit_receipts_advance_once_without_changing_seed(inference):
    f=inference
    for index in (1,2):
        f.terminal(f.smoke,index,'native')
    f.queue.append('candidate')
    training.train_main_model(f.work)
    assert len(f.calls)==1
    assert read_json(f.smoke/'protocol.json')['seeds']==[667343]


def test_interrupted_candidate_artifact_prevents_automatic_resource_retry(inference):
    f=inference
    f.terminal(f.smoke,1,with_candidate=True)
    with pytest.raises(ValueError,match='terminal non-resource failure'):
        training.train_main_model(f.work)
    assert not f.calls and not (f.smoke/'retries').exists()


def test_native_first_attempt_candidate_blocks_retry_after_second_attempt_budget_exit(inference):
    f=inference
    f.terminal(f.smoke,1,'native',with_candidate=True)
    archived=next((f.work.output/'cli_runtime').glob('*/runs/*/candidate_*/candidate.npz'))
    before=(digest(archived),archived.stat().st_mtime_ns)
    f.queue.append('budget')
    with pytest.raises(ValueError,match='terminal non-resource failure'):
        training.train_main_model(f.work)
    assert len(f.calls)==1 and f.calls[0][1]=='bare_attempt_2'
    assert not (f.smoke/'retries').exists()
    assert (digest(archived),archived.stat().st_mtime_ns)==before


def test_retry_rejects_changed_public_preset_before_starting_another_cli(inference):
    f=inference
    f.queue.extend(['timeout','interrupt'])
    with pytest.raises(KeyboardInterrupt):
        training.train_main_model(f.work)
    changed=read_json(f.preset)
    changed['budget']['max_wall_seconds']=9.
    atomic_json(f.preset,changed)
    with pytest.raises(ValueError):
        training.train_main_model(f.work)
    assert len(f.calls)==2


def test_legacy_success_manifest_is_preserved_and_recovery_is_a_direct_output(inference):
    f=inference
    f.queue.append('candidate')
    training.train_main_model(f.work)
    report=f.work.output/'checkpoints/main_manifest.json'
    legacy=read_json(report)
    del legacy['inference_smoke']['recovery_receipt']
    atomic_json(report,legacy)
    before=(digest(report),report.stat().st_mtime_ns)
    result=training.train_main_model(f.work)
    assert (digest(report),report.stat().st_mtime_ns)==before
    assert len(f.calls)==1
    receipts=[path for path in result['outputs'] if path.name=='inference_receipt.json']
    assert receipts==[(f.smoke/'inference_receipt.json').resolve()]
    assert read_json(receipts[0])['status']=='FINITE_PUBLIC_CANDIDATE'
