from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from ffgd.contracts import Candidate, PoseConstraint, Snapshot, TaskSpec
from ffgd.validation import input_identity
from ffgd.v2 import spec_test96


@pytest.fixture(autouse=True)
def script_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]/'scripts'))


@pytest.fixture
def planning_archive(tmp_path,monkeypatch):
    from ffgd_verify_multimodal import metrics

    run,folder = tmp_path/'archive',tmp_path/'request'
    candidate_dir = run/'candidate_000'
    candidate_dir.mkdir(parents=True)
    snapshot = Snapshot('software-model',1,np.zeros(3))
    task = TaskSpec(8.,(PoseConstraint(8.,0,np.zeros(3),np.eye(3)),))
    candidate = Candidate(np.zeros((24,17)),task.duration,7)
    np.savez(run/'initial_state.npz',state=snapshot.state,mask=snapshot.mask,model_hash=snapshot.model_hash)
    np.savez(candidate_dir/'candidate.npz',control=candidate.control,duration=candidate.duration,seed=candidate.seed)
    counts = dict(energy_evaluations=2,gradient_evaluations=1,local_metric_refreshes=1)
    queries = dict(attempted_energy_evaluations=2,full_energy_gradients=1,local_metric_refreshes=1)
    quality = dict(peak_torque_ratio=.2)
    errors = [dict(time=8.,position_m=.003,rotation_rad=.02)]
    report = dict(status='PLAN_VALID',input_unchanged=True,gates=dict(physics=True),output_candidate_hash=candidate.identity,
                  input_hash=input_identity(candidate,snapshot,task),motion_quality=quality,task_errors=errors)
    raw = dict(index=0,seed=7,status='PLAN_VALID',sampled=True,validated=True,validation=report,
               observed_network_calls=0,total_physical_counts=counts,query_counters=queries,validation_elapsed_seconds=14.,
               identity=candidate.identity)
    method = 'V2_FLOATING_MULTIMODE'
    problem = dict(initial=dict(snapshot_file='initial_state.npz'),task=dict(duration=8.))
    profile = dict(scope='SOFTWARE_FIXTURE_ONLY')
    budget = dict(seeds=[7],max_wall_seconds=450,sampling=dict(steps=32))
    data = {
        run/'manifest.json':dict(end='software',source_hash='source',resources=dict(reserved_cpus=4),wall_seconds=17.),
        run/'planning_manifest.json':dict(method=method,profile=profile,total_physical_budget=dict(total=counts,scope='BACKEND_ONLY'),
            budget=budget,initial_state_hash='initial',robot_model_hash=snapshot.model_hash,scene_hash='scene',
            public_reference_origin_sha256='origins',public_prior=dict(reference_receipt_sha256='reference')),
        run/'architecture_sentinel.json':dict(forbidden_calls=[],file_audit_enforced=True,call_audit_backend='trace'),
        run/'submitted_problem.json':problem,
        run/'problem.json':problem,
        run/'planning_result.json':dict(requested_candidates=1,records=[raw],selected_index=0,v1_selected_index=0,
                                        valid=1,wall_seconds=15.,quality_ranking=[dict(index=0,score=.5)]),
        candidate_dir/'candidate.json':raw,
        candidate_dir/'validation.json':report,
    }
    identity = dict(snapshot=snapshot,task=task,code='source',cpu_threads=4,initial='initial',scene='scene',reference='reference')
    config = dict(candidate_seeds=[7],wall_seconds=[450],physical_budget=counts)
    row = dict(metrics(raw,task.duration),accounting=counts,energy_query_counters=queries,status_detail=None,
               validation_elapsed_seconds=14.,terminal_errors=errors,motion_quality=quality,motion_quality_score=.5,selected=True)
    original = dict(run=str(run),records=[row],profile=profile,initial_state_hash='initial',scene_hash='scene',
                    public_reference_origin_sha256='origins',selection=0,v1_selection=0,unit_wall_seconds=15.,setup_and_process_wall_seconds=17.)
    monkeypatch.setattr(spec_test96,'read_json',lambda path: deepcopy(data[path]))

    def audit(stage):
        data[folder/'verified_stage.json'] = stage
        return spec_test96._audit_planning_group(folder,stage,method,problem,identity=identity,profile=profile,config=config)

    return original,audit


@pytest.mark.parametrize('field,value',[
    ('terminal_position_mm',123.),('motion_quality',dict(peak_torque_ratio=.99)),('motion_quality_score',.99),
    ('v1_selection',None),('unit_wall_seconds',1.),
])
def test_statistics_summary_cannot_change_independently_of_raw_archive(planning_archive,field,value):
    original,audit = planning_archive
    assert audit(original)[0]['native_strict_verdict_records'] == 1
    changed = deepcopy(original)
    (changed if field in changed else changed['records'][0])[field] = value
    with pytest.raises(ValueError,match='differs from the source record|differ in registered seeds'):
        audit(changed)


def test_no_timeout_measurement_can_be_fabricated_from_empty_archive(tmp_path,monkeypatch):
    from ffgd_verify_multimodal import metrics

    problem = dict(task=dict(duration=8.))
    cap = dict(energy_evaluations=36,gradient_evaluations=12,local_metric_refreshes=12)
    row = metrics(dict(index=0,seed=7,status='PROCESS_TIMEOUT'),8.)
    row.update(failures=['PROCESS_TIMEOUT'],accounting=dict.fromkeys(cap,0),accounting_incomplete=True,validation_elapsed_seconds=None)
    stage = dict(run=None,selection=None,v1_selection=None,records=[row],runtime_attempts=[{}])
    monkeypatch.setattr(spec_test96,'read_json',lambda _:stage)
    monkeypatch.setattr(spec_test96,'_audit_process_failures',lambda *_: None)
    config = dict(candidate_seeds=[7],physical_budget=cap)
    identity = dict(runtime=tmp_path,problem_file=tmp_path/'problem.json')
    def audit():
        return spec_test96._audit_planning_group(tmp_path,stage,'V2_FLOATING_MULTIMODE',problem,
                                                identity=identity,profile={},config=config)
    assert audit()[0]['process_failed_requests'] == 1
    row['terminal_position_mm'] = 0.
    with pytest.raises(ValueError,match='unmeasured process failure'):
        audit()
