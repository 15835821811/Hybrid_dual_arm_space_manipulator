"""Software selection matrix; no training, diffusion or physical rollout runs."""
from copy import deepcopy
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace

import pytest

from ffgd.orchestration import atomic_json
from ffgd.v2 import spec_training as training
from ffgd.v2.history import digest, read_json


FIELDS=('joint_path_max_rad','terminal_joint_max_rad','tip_path_max_m','base_path_max_translation_m',
        'base_path_max_rotation_rad','terminal_base_rotation_rad','terminal_base_translation_m')
SEEDS=[101,103,107]


@pytest.fixture
def matrix(tmp_path,monkeypatch):
    import ffgd_v2_hint16
    import ffgd_v2_prior_ablation

    root=tmp_path/'SOFTWARE_ONLY'
    output=root/'artifacts'
    tasks=['dev_a','dev_b']
    stages={}
    for task in tasks:
        for model in ('M0','M1','M2','M3'):
            for method in ('bare','guided'):
                run=root/'raw'/task/model/method
                for index in range(3):
                    path=run/f'candidate_{index:03d}/candidate.npz'
                    path.parent.mkdir(parents=True)
                    path.write_bytes(b'SOFTWARE_CANDIDATE_ONLY')
                stages[task,model,method]=dict(run=str(run),selection=None,unit_wall_seconds=100.,
                    records=[dict(seed=seed,candidate_index=index,status='REJECTED',observed_validator_status='REJECTED',
                                  failures=['task'],initial_noise_hash=f'noise-{seed}',terminal_position_mm=30.,
                                  terminal_rotation_deg=2.) for index,seed in enumerate(SEEDS)],
                    software_diversity=1.)
    old=[]
    problems=[]
    for task in tasks:
        row=dict(id=task,sha256='software-public-'+task)
        problems.append(row)
        old.append(dict(row,arms=dict(H1={method:stages[task,'M0',method] for method in ('bare','guided')})))
    hint=output/'diagnostics/hint16'
    atomic_json(hint/'comparison.json',dict(cases=old))
    atomic_json(hint/'manifest.json',dict(candidate_seeds=SEEDS,problems=problems))
    atomic_json(output/'diagnostics/endpoint_decision.json',dict(strategy='H1'))
    models={}
    for model in ('M0','M1','M2','M3'):
        file=root/f'{model}.pt'
        file.write_bytes(b'SOFTWARE_WEIGHTS_ONLY')
        models[model]=dict(checkpoint=str(file),checkpoint_hash=digest(file))
    atomic_json(output/'checkpoints/ablation_manifest.json',dict(models=models))
    work=SimpleNamespace(root=root,output=output,progress=lambda _:None,
                         config=dict(initial_budgets=dict(physical_optimization=dict(
                             gradient_evaluations=12,local_metric_refreshes=12,energy_evaluations=36))))
    monkeypatch.setattr(ffgd_v2_hint16,'_planner_snapshot',lambda *_:(root,'software-source'))
    monkeypatch.setattr(ffgd_v2_hint16,'_check_public_case',lambda folder,case:folder/case['id']/'problem.json')
    monkeypatch.setattr(training,'_evaluate_condition',lambda _work,folder,_backend,_source,task,_checkpoint,_seeds,method:
                        deepcopy(stages[task.parent.name,folder.name,method]))
    def diversity(stage,_task):
        available=[row for row in stage['records'] if (Path(stage['run'])/f'candidate_{row["candidate_index"]:03d}/candidate.npz').is_file()]
        return [{field:stage['software_diversity'] for field in FIELDS} for _ in combinations(available,2)]
    monkeypatch.setattr(ffgd_v2_prior_ablation,'_path_signatures',diversity)
    return work,stages


def run(matrix):
    work,_=matrix
    training.compare_conditions(work)
    folder=work.output/'ablations/conditions'
    return read_json(folder/'decision.json'),read_json(folder/'comparison.json')


@pytest.mark.parametrize('primary',['strict','near'])
def test_primary_metrics_win_before_any_secondary_tradeoff(matrix,primary):
    _,stages=matrix
    for (task,model,method),stage in stages.items():
        if model=='M3':
            stage['unit_wall_seconds']=1000.
            stage['software_diversity']=.01
            if primary=='strict' and method=='guided':
                stage['records'][0].update(status='PLAN_VALID',observed_validator_status='PLAN_VALID',failures=[])
            if primary=='near' and method=='bare':
                stage['records'][0]['terminal_position_mm']=10.
    choice,_=run(matrix)
    assert choice['winner']=='M3'
    assert not choice['selection_evidence']['secondary_applied']
    assert choice['selection_evidence']['reason']==('STRICT_GUIDED_TASKS' if primary=='strict' else 'BARE_NEAR')
    assert choice['test96_used'] is False


def test_exact_primary_tie_uses_unweighted_paired_dominance(matrix):
    _,stages=matrix
    for (_,model,method),stage in stages.items():
        if model=='M3':
            stage['unit_wall_seconds']=50.
            stage['software_diversity']=2.
        if model=='M2' and method=='guided':
            for row in stage['records']:
                row['failures'].append('clearance')
    choice,comparison=run(matrix)
    evidence=choice['selection_evidence']
    assert choice['winner']=='M3' and evidence['secondary_status']=='M3_DOMINATES'
    assert evidence['paired_physics_candidates']==6 and evidence['paired_diversity_seed_pairs']==6
    metric=evidence['secondary_metrics']['failed_gate/clearance']
    assert metric['paired_samples']==6 and metric['paired_tasks']==2
    assert metric['M2']==1. and metric['M3']==0.
    assert comparison['summary']['M2']['guided_requested']==comparison['summary']['M3']['guided_requested']==6


@pytest.mark.parametrize('case',['tie','tradeoff','m2_dominates'])
def test_ties_tradeoffs_and_m2_dominance_select_m2(matrix,case):
    _,stages=matrix
    for (_,model,_),stage in stages.items():
        if model=='M3':
            stage['unit_wall_seconds']=50. if case=='tradeoff' else 150. if case=='m2_dominates' else 100.
            stage['software_diversity']=.5 if case=='tradeoff' else 1.
    choice,_=run(matrix)
    assert choice['winner']=='M2'
    assert choice['selection_evidence']['secondary_status']=={
        'tie':'EXACT_TIE','tradeoff':'INCOMPARABLE_TRADEOFF','m2_dominates':'M2_DOMINATES'}[case]


def test_resource_unmeasured_is_not_a_zero_physical_or_diversity_score(matrix):
    _,stages=matrix
    for (_,model,_),stage in stages.items():
        if model=='M2':
            stage['run']=None
            stage['unit_wall_seconds']=1.
            for row in stage['records']:
                row.update(status='PROCESS_TIMEOUT',observed_validator_status=None,failures=['PROCESS_TIMEOUT'],
                           initial_noise_hash=None,terminal_position_mm=None,terminal_rotation_deg=None)
    choice,comparison=run(matrix)
    evidence=choice['selection_evidence']
    assert choice['winner']=='M2' and evidence['secondary_status']=='UNMEASURED'
    assert evidence['paired_physics_candidates']==0 and evidence['paired_physics_status']=='UNMEASURED'
    assert evidence['secondary_metrics']['guided_wall_seconds']['M2'] is None
    assert evidence['secondary_metrics']['diversity/joint_path_max_rad']['M2'] is None
    assert 'failed_gate/PROCESS_TIMEOUT' not in evidence['secondary_metrics']
    summary=comparison['summary']['M2']
    assert summary['bare_requested']==6 and summary['bare_pose_measured']==0
    assert summary['bare_pose_unmeasured_statuses']=={'PROCESS_TIMEOUT':6}
    assert summary['bare_measured_outside_near']==0


def test_diversity_compares_matching_seed_pairs_not_survivor_list_position(matrix):
    _,stages=matrix
    for (_,model,method),stage in stages.items():
        if model=='M2' and method=='bare':
            (Path(stage['run'])/'candidate_001/candidate.npz').unlink()
            stage['records'][1].update(status='INCOMPLETE_VALIDATION',observed_validator_status=None,
                                       terminal_position_mm=None,terminal_rotation_deg=None)
    choice,_=run(matrix)
    evidence=choice['selection_evidence']
    assert evidence['paired_diversity_seed_pairs']==2
    assert [row['seeds'] for row in evidence['secondary_metrics']['diversity/joint_path_max_rad']['paired_values']]==[[101,107],[101,107]]
    assert evidence['secondary_status']=='UNMEASURED'


@pytest.mark.parametrize('corrupt',['missing_seed','reversed_seed','duplicate_task','noise'])
def test_incomplete_or_unpaired_declared_matrix_is_rejected(matrix,corrupt):
    work,stages=matrix
    stage=stages['dev_a','M3','bare']
    if corrupt=='missing_seed':
        stage['records'].pop()
    elif corrupt=='reversed_seed':
        stage['records'].reverse()
    elif corrupt=='noise':
        stage['records'][0]['initial_noise_hash']='other-noise'
    else:
        path=work.output/'diagnostics/hint16/comparison.json'
        old=read_json(path)
        old['cases'][1]=old['cases'][0]
        atomic_json(path,old)
    with pytest.raises(ValueError):
        training.compare_conditions(work)


def test_selection_publication_is_repeatable_and_preserves_requested_denominators(matrix):
    first,comparison=run(matrix)
    again,_=run(matrix)
    assert first==again
    assert all(row['bare_requested']==row['guided_requested']==6 for row in comparison['summary'].values())
    assert first['selection_evidence']['noise_pairing']['guided']==dict(paired=6,both_observed=6)
