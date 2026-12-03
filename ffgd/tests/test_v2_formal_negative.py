"""Software fixtures for preserving audited negative results without a physical PASS."""
from collections import Counter
from types import SimpleNamespace

import pytest

from ffgd.orchestration import atomic_json
from ffgd.v2.campaign import BlockedWork
from ffgd.v2.history import digest, read_json
from ffgd.v2 import spec_guidance
from ffgd.v2.spec_test96 import _planning_observation_coverage


def _development(tmp_path, monkeypatch):
    output = tmp_path/'output'
    work = SimpleNamespace(root=tmp_path, output=output, config={'test96_config': 'test96.json'})
    options_path = tmp_path/'guidance.json'
    checkpoint = tmp_path/'weights.pt'
    profile = tmp_path/'profile.json'
    thresholds = dict(propagation=1e-9,actuator_nm=1e-8)
    durations = [4.5,5.5,10.,14.,16.]
    plan = dict(checkpoint=str(checkpoint),profile=str(profile),scope='SOFTWARE_FIXTURE_ONLY')
    methods = {'G2':(spec_guidance.GUIDED,plan)}
    atomic_json(options_path, {'scope': 'SOFTWARE_FIXTURE_ONLY'})
    checkpoint.write_bytes(b'SOFTWARE_FIXTURE_ONLY')
    atomic_json(profile,{'tolerance':'software profile'})
    atomic_json(tmp_path/'test96.json', {'candidate_seeds': [11, 17, 23], 'numerical_calibration_durations_s': durations})
    atomic_json(output/'diagnostics/endpoint_decision.json', {'strategy': 'H1'})
    atomic_json(output/'ablations/baseline_audit.json', {'scope': 'SOFTWARE_FIXTURE_ONLY'})
    atomic_json(output/'ablations/guidance/planner_identity.json', {'ffgd_sha256': 'software-fixture'})
    atomic_json(output/'ablations/guidance/protocol.json',dict(methods=methods,tasks=[dict(id='development_fixture')],
                source_sha256='software-fixture',checkpoint_sha256=digest(checkpoint),numerical_profile_sha256=digest(profile)))
    atomic_json(output/'ablations/physics_calibration.json',dict(threshold_profile=read_json(profile),
                numerical_profile_sha256=digest(profile),absolute_tolerances=thresholds,
                records=[dict(duration_seconds=duration,passed=True) for duration in durations]))
    atomic_json(output/'ablations/guidance/comparison.json', {
        'selected_inloop': 'G2', 'source_sha256':'software-fixture',
        'cases': [{'id': 'development_fixture', 'stages': {'G2': {'run': None, 'selection': None}}, 'order': ['G2']}],
    })
    monkeypatch.setattr(spec_guidance, '_options', lambda _: (dict(score_policy='fixture',propagation_absolute_atol=1e-9,
                                                                 actuator_absolute_atol_nm=1e-8),options_path))
    monkeypatch.setattr(spec_guidance, '_shared_plan', lambda *_: plan)
    monkeypatch.setattr(spec_guidance, '_methods', lambda *_: methods)
    with pytest.raises(BlockedWork, match='开发'):
        spec_guidance.freeze_formal_plan(work)
    return work


def _formal(work, *, other_success=False, complete=True, missing_candidate=False, unselected_b5_pass=False,
            b5_unobserved=False, b5_partial=False, selected_b5_pass=False):
    output = work.output
    cases = []
    for index in range(96):
        arms = {}
        for method in ('B0', 'B1', 'B2', 'B3', 'B4', 'B5'):
            records = [{'seed': seed, 'status': 'REJECTED'} for seed in (11, 17, 23)]
            if method == 'B5' and (b5_unobserved or (b5_partial and index)):
                records = [{'seed': seed, 'status': 'PROCESS_TIMEOUT', 'accounting_incomplete': True} for seed in (11, 17, 23)]
            success = index == 0 and (method == 'B0' and other_success or method == 'B5' and selected_b5_pass)
            if success or (index == 0 and method == 'B5' and unselected_b5_pass):
                records[0]['status'] = 'PLAN_VALID'
            if missing_candidate and index == 0 and method == 'B0':
                records.pop()
            arms[method] = {'run': None, 'selection': 0 if success else None, 'records': records}
        cases.append({'id': f'fixture_{index:03d}', 'arms': arms})
    comparison = output/'benchmarks/test96/comparison.json'
    audit = comparison.with_name('audit.json')
    holdout = comparison.parent/'frozen/manifest.json'
    atomic_json(holdout,dict(problems=[dict(id=row['id'],path=f"{row['id']}/public/problem.json") for row in cases]))
    atomic_json(comparison, {'cases': cases, 'requested_candidates': 1728,
                            'manifest_sha256':digest(holdout),
                            'freeze_sha256': digest(output/'ablations/freeze_manifest.json')})
    statuses = Counter(row['status'] for case in cases for group in case['arms'].values() for row in group['records'])
    atomic_json(audit, {'comparison_sha256': digest(comparison), 'requests': 1728,
                       'optimized_requests': 1440, 'statuses': dict(statuses),
                       'observation_coverage':_planning_observation_coverage(cases)})
    atomic_json(output/'campaign_state.json', {'work_units': {
        'T52': {'status': 'DONE' if complete else 'RUNNING',
                'outputs': [{'path': str(audit), 'sha256': digest(audit)}]},
    }})
    return comparison, audit


@pytest.mark.parametrize('other_success', [False, True])
def test_audited_negative_preserves_original_evidence_and_stays_blocked(tmp_path, monkeypatch, other_success):
    work = _development(tmp_path, monkeypatch)
    folder = work.output/'ablations/e2e_smoke'
    development = folder/'development_no_strict_pass.json'
    comparison, audit = _formal(work, other_success=other_success)
    originals = {path: (digest(path), path.stat().st_mtime_ns) for path in (development, comparison, audit)}
    with pytest.raises(BlockedWork, match='0/288'):
        spec_guidance.freeze_formal_plan(work)
    formal = folder/'formal_no_b5_strict_pass.json'
    receipt = read_json(formal)
    assert receipt['T46_status'] == 'BLOCKED' and not receipt['core_PLAN_VALID_established']
    assert receipt['classification'] == ('B5_ZERO_WITH_OTHER_METHOD_SUCCESS' if other_success
                                          else 'ALL_METHODS_ZERO_STRICT_SUCCESS')
    assert receipt['methods_with_strict_success'] == (['B0'] if other_success else [])
    assert receipt['requested_candidates'] == 1728
    assert receipt['methods']['B0']['candidate_passes'] == int(other_success)
    assert receipt['methods']['B0']['tasks_passed'] == int(other_success)
    assert receipt['methods']['B5']['candidate_passes'] == 0
    assert all(row['candidates'] == 288 and row['tasks'] == 96 for row in receipt['methods'].values())
    assert receipt['comparison_sha256'] == digest(comparison)
    assert receipt['audit_sha256'] == digest(audit)
    assert receipt['development_receipt_sha256'] == digest(development)
    unchanged = digest(formal), formal.stat().st_mtime_ns
    with pytest.raises(BlockedWork, match='0/288'):
        spec_guidance.freeze_formal_plan(work)
    assert unchanged == (digest(formal), formal.stat().st_mtime_ns)
    assert all(value == (digest(path), path.stat().st_mtime_ns) for path, value in originals.items())
    assert not (folder/'manifest.json').exists()


def test_unevaluated_b5_writes_infrastructure_evidence_without_scientific_negative(tmp_path,monkeypatch):
    work = _development(tmp_path,monkeypatch)
    comparison, audit = _formal(work,b5_unobserved=True)
    folder = work.output/'ablations/e2e_smoke'
    with pytest.raises(BlockedWork):
        spec_guidance.freeze_formal_plan(work)
    receipt = read_json(folder/'formal_b5_observation_insufficient.json')
    assert receipt['scope'] == 'FROZEN_TEST96_INSUFFICIENT_PHYSICAL_EVIDENCE'
    assert receipt['requested_candidates'] == 1728
    assert receipt['observation_coverage']['methods']['B5']['strict_verdict_candidates'] == 0
    assert receipt['observation_coverage']['methods']['B5']['infrastructure_candidates'] == 288
    assert receipt['comparison_sha256'] == digest(comparison) and receipt['audit_sha256'] == digest(audit)
    assert not (folder/'formal_no_b5_strict_pass.json').exists()


def test_partly_evaluated_b5_records_the_observed_subset(tmp_path,monkeypatch):
    work = _development(tmp_path,monkeypatch)
    _formal(work,b5_partial=True)
    with pytest.raises(BlockedWork,match='0/288'):
        spec_guidance.freeze_formal_plan(work)
    receipt = read_json(work.output/'ablations/e2e_smoke/formal_no_b5_strict_pass.json')
    assert receipt['physical_coverage_scope'] == 'OBSERVED_B5_SUBSET'
    assert receipt['observation_coverage']['methods']['B5']['strict_verdict_candidates'] == 3
    assert receipt['observation_coverage']['methods']['B5']['infrastructure_candidates'] == 285


def test_unfinished_T52_cannot_publish_a_formal_negative(tmp_path, monkeypatch):
    work = _development(tmp_path, monkeypatch)
    _formal(work, complete=False)
    with pytest.raises(BlockedWork, match='开发'):
        spec_guidance.freeze_formal_plan(work)
    assert not (work.output/'ablations/e2e_smoke/formal_no_b5_strict_pass.json').exists()


def test_formal_smoke_uses_audited_selected_original_only_after_T52(tmp_path,monkeypatch):
    work = _development(tmp_path,monkeypatch)
    checked = []

    def verified(stage,problem,task,freeze):
        checked.append((stage['selection'],problem,task['id'],freeze['head_sha256']))
        return dict(task=task['id'],selected=stage['selection'])

    monkeypatch.setattr(spec_guidance,'_verified_smoke_case',verified)
    _formal(work,complete=False,selected_b5_pass=True)
    with pytest.raises(BlockedWork,match='开发'):
        spec_guidance.freeze_formal_plan(work)
    smoke = work.output/'ablations/e2e_smoke/manifest.json'
    assert not smoke.is_file() and checked == []
    _,audit = _formal(work,selected_b5_pass=True)
    spec_guidance.freeze_formal_plan(work)
    receipt = read_json(smoke)
    assert receipt['formal_audit_sha256'] == digest(audit)
    assert receipt['accepted_examples'] == [dict(task='fixture_000',selected=0)]
    assert checked == [(0,work.output/'benchmarks/test96/frozen/fixture_000/public/problem.json','fixture_000','software-fixture')]


@pytest.mark.parametrize('field',['development_methods','development_task_metadata','calibration_profile'])
def test_t46_refuses_a_different_developed_or_calibrated_protocol(tmp_path,monkeypatch,field):
    work = _development(tmp_path,monkeypatch)
    base = work.output/'ablations'
    freeze = base/'freeze_manifest.json'
    original = digest(freeze)
    if field == 'development_methods':
        file = base/'guidance/protocol.json'
        report = read_json(file)
        report['methods']['G2'][1]['scope'] = 'changed guidance mode'
    elif field == 'development_task_metadata':
        file = base/'guidance/protocol.json'
        report = read_json(file)
        report['tasks'][0]['public_file'] = 'different_task.json'
    else:
        file = base/'physics_calibration.json'
        report = read_json(file)
        report['threshold_profile']['tolerance'] = 'unvalidated physical tolerance'
    atomic_json(file,report)
    with pytest.raises(ValueError,match='completed guidance development protocol|completed physics calibration'):
        spec_guidance.freeze_formal_plan(work)
    assert digest(freeze) == original


def test_development_protocol_can_be_reused_across_guidance_stages(tmp_path,monkeypatch):
    import ffgd_v2_hint16

    work = SimpleNamespace(root=tmp_path,output=tmp_path/'campaign')
    output = work.output/'ablations/guidance'
    holdout = work.output/'diagnostics/hint16/manifest.json'
    atomic_json(holdout,dict(problems=[dict(id='software',stratum='layer')]))
    plan = dict(checkpoint=str(holdout),profile=str(holdout))
    methods = {'G2':(spec_guidance.GUIDED,plan)}
    monkeypatch.setattr(ffgd_v2_hint16,'_check_public_case',lambda *_: holdout)
    monkeypatch.setattr(ffgd_v2_hint16,'_planner_snapshot',lambda *_: (output,'software-source'))
    monkeypatch.setattr(spec_guidance,'_shared_plan',lambda *_: plan)
    monkeypatch.setattr(spec_guidance,'_methods',lambda *_: methods)
    options = dict(development_tasks_per_stratum=1)
    first = spec_guidance._development(work,options,output)
    protocol = output/'protocol.json'
    original = digest(protocol), protocol.stat().st_mtime_ns
    assert spec_guidance._development(work,options,output) == first
    assert (digest(protocol),protocol.stat().st_mtime_ns) == original


@pytest.mark.parametrize('corruption', ['audit_hash', 'missing_candidate', 'unselected_b5_pass'])
def test_corrupt_or_incomplete_formal_evidence_cannot_be_a_scientific_negative(tmp_path, monkeypatch, corruption):
    work = _development(tmp_path, monkeypatch)
    _, audit = _formal(work, missing_candidate=corruption == 'missing_candidate',
                       unselected_b5_pass=corruption == 'unselected_b5_pass')
    if corruption == 'audit_hash':
        atomic_json(audit, dict(read_json(audit), changed_after_T52=True))
    with pytest.raises(ValueError):
        spec_guidance.freeze_formal_plan(work)
    assert not (work.output/'ablations/e2e_smoke/formal_no_b5_strict_pass.json').exists()
