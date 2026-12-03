"""Run independent native demonstrations after the scientific protocol is frozen."""
from copy import deepcopy
from pathlib import Path

import mujoco
import numpy as np
import torch

from ffgd.contracts import Candidate, TaskSpec
from ffgd.orchestration import atomic_json
from ffgd.validation import validate
from ffgd.v2.dataset import _exclude_holdout, _serialize_anchor
from ffgd.v2.family_modes import FamilyFactory, _world_poses, slot_spec
from ffgd.v2.history import check_digest, digest, read_json
from ffgd_v2_guidance_ablation import run_budgeted_case, stage_outputs
from ffgd_v2_hint16 import _planner_snapshot, _replace_file
from ffgd_v2_render import render_saved_execution
from ffgd_v2_test96 import _execute_and_replay, _training_start_positions


def _prepare_capture(root, request, folder):
    source=root/request['pre_capture_source']
    captured = read_json(source)
    original_policy = captured['task']['terminal_policy']
    captured['id']='v2_pre_capture'
    captured['split']='APPLICATION'
    captured['task']['terminal_policy']='zero_derivatives'
    captured['description'] = ('Independent V2 pre-capture demonstration with the existing public world targets, '
                               'hold intervals and geometry. Final derivatives use the 323-coordinate rest boundary.')
    file=folder/'public'/'problem.json'
    _replace_file(file,captured)
    return file,dict(kind='pre_capture',source=str(source),source_sha256=digest(source),source_terminal_policy=original_policy,
                     application_terminal_policy='zero_derivatives',contact_scope='pre_capture_noncontact')


def _seven_targets(anchor,profile):
    robot,prop,codec,task = (anchor[key] for key in ('robot','prop','codec','task'))
    times = np.linspace(0.,task.duration,8)[1:]
    grid=np.unique(np.r_[0.,np.linspace(0.,task.duration,112),times])
    free=codec.encode(anchor['control'])
    states,_=prop.native_rollout(codec,free,len(grid)-1,grid)
    scratch=robot.restore(anchor['snapshot'])
    goals=list(task.poses)
    points=[]
    for time in times[:-1]:
        scratch.qpos[:]=states[np.searchsorted(grid,time)]
        mujoco.mj_kinematics(robot.model,scratch)
        pose=_world_poses(robot,scratch,time,profile)[0]
        points.append(pose.position)
        goals.append(pose)
    points.append(task.poses[0].position)
    if np.min(np.linalg.norm(np.diff(points,axis=0),axis=1)) < .002:
        return None
    return TaskSpec(task.duration,tuple(goals))


def _prepare_admitted(folder,name,index,generator,profile,excluded,config):
    public=folder/'public/problem.json'
    receipt=folder/'fixture.json'
    if receipt.is_file():
        row=read_json(receipt)
        check_digest(public,row['public_problem_sha256'])
        check_digest(public.parent/'initial_state.npz',row['public_initial_sha256'])
        return public,row
    factory=FamilyFactory(generator,profile,excluded)
    slot=slot_spec(index,'APPLICATION',generator)
    slot.update(id='v2_'+name, durations=[8.,12.], active=False)
    ledger=[]
    for trial in range(generator['max_task_attempts']):
        rng=np.random.default_rng(np.random.SeedSequence([config['fixture_seed'],index,trial]))
        anchor,cause=factory.propose(slot,rng)
        if anchor is not None and name=='continuum_seven':
            task=_seven_targets(anchor,profile)
            if task is None:
                cause='WAYPOINTS_TOO_CLOSE'
            else:
                candidate=Candidate(anchor['control'],task.duration,0)
                report=validate(candidate,anchor['snapshot'],task,anchor['prop'],anchor['codec'],anchor['geometry'],profile)
                if report['status']=='PLAN_VALID':
                    anchor.update(task=task,report=report)
                else:
                    cause='WAYPOINT_REFERENCE_'+report['status']
        ledger.append(dict(attempt=trial,reason=cause))
        atomic_json(folder/'fixture_attempts.json',ledger)
        if cause is None:
            saved=_serialize_anchor(folder,slot,anchor,ledger[-1])
            row=dict(kind=name,public_problem_sha256=saved['public_sha256'],public_initial_sha256=saved['state_sha256'],
                     validated_timed_poses=len(anchor['task'].poses),offline_fixture_validation='PLAN_VALID',
                     native_reference_clearance_m=anchor['report']['minimum_clearance'])
            atomic_json(receipt,row)
            return public,row
    raise ValueError(f'Application fixture generation exhausted: {name}')


def run_applications(root,output,campaign,progress):
    torch.set_num_threads(1)
    config_file=root/'configs/ffgd/v2/applications.json'
    config=read_json(config_file)
    state=read_json(output.parent.parent/'campaign_state.json')
    selected=stage_outputs(state,'S4')['selected_plan.json']
    paper=stage_outputs(state,'S6')['paper_evidence.json']
    test96=stage_outputs(state,'S5')['test96_holdout.json']
    weights=read_json(stage_outputs(state,'S3')['selected_prior.json'])
    check_digest(weights['checkpoint'],weights['checkpoint_sha256'])
    dataset=Path(weights.get('final_dataset_path',stage_outputs(state,'S2')['prior.npz']))
    excluded=np.vstack((_training_start_positions(dataset), np.asarray(_exclude_holdout(test96))))
    plan=deepcopy(read_json(selected))
    profile=read_json(plan['profile'])
    generator_file=root/'configs/ffgd/v2/families.json'
    generator=read_json(generator_file)
    plan.update(total_physical_budget=config['application_physical_budget'],selection_policy='pareto_v2')
    plan['budget'].update(seeds=config['candidate_seeds'],max_wall_seconds=config['max_application_wall_seconds'])
    plan['budget']['sampling']['guide_steps']=config['application_physical_budget']['gradient_evaluations']
    work=output.parent/'work'
    work.mkdir(parents=True,exist_ok=True)
    inputs=dict(application_config_sha256=digest(config_file), method_sha256=digest(selected),
                paper_sha256=digest(paper), test96_sha256=digest(test96), checkpoint_sha256=weights['checkpoint_sha256'],
                generator_sha256=digest(generator_file), runner_sha256=digest(Path(__file__)))
    _replace_file(work/'inputs.json',inputs)
    source_root, source=_planner_snapshot(root,work)
    cases=(
        _prepare_capture(root,config,work/'pre_capture'),
        _prepare_admitted(work/'continuum_seven','continuum_seven',0,generator,profile,excluded,config),
        _prepare_admitted(work/'hybrid_coordination','hybrid_coordination',7,generator,profile,excluded,config),
    )
    assets=[]
    reports=[]
    execution_config=stage_outputs(state,'S5')['native_execution.json']
    for file,identity in cases:
        name=identity['kind']
        progress(dict(operation='APPLICATION_PLANNING_AND_NATIVE_REPLAY',application=name,completed=len(reports),requested=3))
        directory=work/name
        generated=run_budgeted_case(directory/'planning',file,'GUIDED_DIFFUSION',plan,source_root,source)
        actual=_execute_and_replay(directory/'execution',generated,execution_config,source_root,
                                   allow_legacy_replay_without_digest=True)
        if actual.get('execution_run'):
            recorded=Path(actual['execution_run'])
            if (recorded/'execution.npz').is_file():
                visuals=output/name
                figures=render_saved_execution(recorded,visuals)
                assets.extend(figures)
                actual['visualizations']=[str(path) for path in figures]
        reports.append(dict(fixture=identity, task=str(file), task_sha256=digest(file), planning=generated, execution=actual))
    report=output/'applications.json'
    atomic_json(report,dict(inputs=inputs,reports=reports,visualization_reference='v6_lite/visualization/latest_saved_renderer.py',
                           native_integration_in_visualization=0))
    complete=all(row['execution']['execution_status']=='EXECUTION_VALID' and row['execution']['replay_status']=='REPLAY_VALID'
                 for row in reports)
    return dict(status='PASSED' if complete else 'FAILED_NEEDS_FIX',outputs=[report,*assets],budget=dict(applications=len(reports)),
                summary='三类应用均通过力矩执行和独立重放' if complete else '三类应用已保留原始判定，仍有个案缺少通过的执行或重放')
