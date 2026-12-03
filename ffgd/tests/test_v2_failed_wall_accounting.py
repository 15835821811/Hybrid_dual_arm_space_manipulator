"""Software-only failed CLI attempts with frozen frontend time accounting."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from ffgd.orchestration import atomic_json
from ffgd.v2.history import digest, read_json
from ffgd.v2.spec_test96 import _audit_planning_group, _audit_process_failures


@pytest.fixture
def failure_case(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]/'scripts'))
    import ffgd_v2_guidance_ablation as guidance

    def run(codes=(124,), strategy='PRIMARY', with_reference=True, frontend=6.9563983):
        folder, runtime = tmp_path/'SOFTWARE_ONLY/method', tmp_path/'SOFTWARE_ONLY/runtime'
        problem_file = tmp_path/'SOFTWARE_ONLY/public/problem.json'
        problem = dict(initial=dict(snapshot_file='initial_state.npz'), task=dict(duration=8.))
        atomic_json(problem_file, problem)
        (problem_file.parent/'initial_state.npz').write_bytes(b'SOFTWARE_INITIAL_BYTES')
        reference_file = tmp_path/'SOFTWARE_ONLY/reference.json'
        reference = dict(schema='ffgd_shared_public_reference_v2',
                    public_problem_sha256=digest(problem_file), public_initial_sha256=digest(problem_file.parent/'initial_state.npz'),
                    policy=dict(strategy='H1'), H0=dict(estimate=None, equivalent_wall_seconds=1.25),
                    PRIMARY=dict(estimate=None, equivalent_wall_seconds=frontend))
        # Raw JSON intentionally permits the malformed NaN fixture below.
        reference_file.write_text(json.dumps(reference), encoding='utf-8')
        cap = dict(gradient_evaluations=12, local_metric_refreshes=12, energy_evaluations=36)
        plan = dict(frontend_separate=True, total_physical_budget=cap,
                    budget=dict(max_wall_seconds=450, seeds=[11, 13, 17], sampling=dict(steps=32)))
        if with_reference:
            plan['public_hint_receipt'] = dict(path=str(reference_file), sha256=digest(reference_file), strategy=strategy)
        method = 'V2_FIXED_QUINTIC' if strategy == 'H0' else 'GUIDED_DIFFUSION'
        calls = []
        commands = []
        def invoke(_folder, name, *args, **kwargs):
            index = int(name.rsplit('_', 1)[1])-1
            code = codes[index]
            result = dict(run=None, status='PROCESS_TIMEOUT' if code == 124 else 'INCOMPLETE_RUN',
                          exit_code=code, elapsed_seconds=12.5+index)
            command = ['-m', 'ffgd.cli', *map(str, args)]
            atomic_json(kwargs['runtime']/'terminal_failure.json', dict(command=['python', *command], outcome=result))
            calls.append(name)
            commands.append(command)
            return result
        monkeypatch.setattr(guidance, 'invoke_cli', invoke)
        stage = guidance.run_budgeted_case(folder, problem_file, method, plan, tmp_path, 'SOFTWARE_SOURCE', runtime_root=runtime)
        def audit(value=stage):
            atomic_json(folder/'verified_stage.json', value)
            identity = dict(runtime=runtime, problem_file=problem_file)
            if with_reference:
                identity['reference'] = digest(reference_file)
            return _audit_planning_group(folder, value, method, problem, identity=identity, profile={},
                                          config=dict(candidate_seeds=[11,13,17], physical_budget=cap))
        return dict(folder=folder, runtime=runtime, problem=problem_file, plan=plan, method=method,
                    stage=stage, audit=audit, calls=calls, command=commands[-1], reference=reference_file,
                    rerun=lambda:guidance.run_budgeted_case(folder, problem_file, method, plan, tmp_path,
                                                            'SOFTWARE_SOURCE', runtime_root=runtime))
    return run


@pytest.mark.parametrize('codes', [(124,), (0xc0000005,124), (0xc0000005,0xc0000005)])
@pytest.mark.parametrize('strategy,frontend', [('H0',1.25), ('PRIMARY',6.9563983)])
def test_failure_adds_selected_frontend_once_and_audits_original_receipts(failure_case,codes,strategy,frontend):
    case = failure_case(codes, strategy)
    stage = case['stage']
    process = sum(12.5+index for index in range(len(codes)))
    assert stage['process_attempt_seconds'] == process
    assert stage['equivalent_frontend_seconds'] == frontend
    assert stage['unit_wall_seconds'] == process+frontend
    assert stage['public_hint_receipt_sha256'] == digest(case['reference'])
    assert len(stage['records']) == 3
    assert all(row['validation_elapsed_seconds'] is None and row['accounting_incomplete'] for row in stage['records'])
    assert case['audit']()[0]['process_failed_requests'] == 3
    originals = {path:(digest(path),path.stat().st_mtime_ns) for path in case['folder'].glob('attempt_*.json')}
    assert case['rerun']() == stage
    assert len(case['calls']) == len(codes)
    assert originals == {path:(digest(path),path.stat().st_mtime_ns) for path in originals}


@pytest.mark.parametrize('field', ['process_attempt_seconds','equivalent_frontend_seconds','unit_wall_seconds',
                                   'public_hint_receipt_sha256'])
def test_failure_timing_summary_cannot_drift_from_frozen_plan(failure_case,field):
    case = failure_case()
    changed = deepcopy(case['stage'])
    changed[field] = 'changed-hash' if field.endswith('sha256') else changed[field]+1.
    with pytest.raises(ValueError,match='timing differs|total time differs'):
        case['audit'](changed)


def test_failure_audit_rejects_wrong_reference_strategy(failure_case):
    case = failure_case()
    plan = read_json(case['folder']/'plan.json')
    plan['public_hint_receipt']['strategy'] = 'H0'
    atomic_json(case['folder']/'plan.json', plan)
    with pytest.raises(ValueError,match='timing differs'):
        case['audit']()


def test_failure_audit_rejects_reference_content_change(failure_case):
    case = failure_case()
    reference = read_json(case['reference'])
    reference['PRIMARY']['equivalent_wall_seconds'] = 0.
    atomic_json(case['reference'], reference)
    with pytest.raises(ValueError,match='frozen task reference'):
        case['audit']()


def test_legacy_failure_without_public_reference_keeps_actual_attempt_time(failure_case):
    case = failure_case(with_reference=False)
    assert case['stage']['unit_wall_seconds'] == 12.5
    assert 'equivalent_frontend_seconds' not in case['stage']
    assert case['audit']()[0]['process_failed_requests'] == 3
    _audit_process_failures(case['folder'], case['stage'], case['runtime'], case['command'])


@pytest.mark.parametrize('frontend', [-1.,float('nan')])
def test_failed_request_rejects_invalid_cached_frontend_time(failure_case,frontend):
    with pytest.raises(ValueError,match='invalid public frontend time'):
        failure_case(frontend=frontend)
