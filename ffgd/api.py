"""Unique main planner: fresh noise -> guided diffusion -> read-only selection.

No expert path, hidden solution, optimizer/search fallback or post-hoc repair is
an accepted input. Model data/labels are only consumed by the training module.
"""
from dataclasses import dataclass,asdict,replace
import hashlib
import json
import time
import os
from pathlib import Path
import numpy as np
import torch
from .contracts import Candidate,array_hash
from .trajectory import BOUNDARY_ORIGINS,Boundary,BoundaryCodec,basis
from .physics import DifferentiableTree
from .propagation import Propagator
from .geometry import Geometry
from .costs import MultiSpaceEnergy
from .diffusion import sample,SamplingBudget
from .conditioning import encode_condition,CONDITION_SCHEMA
from .model_io import load_model,normalize_condition
from .validation import validate,input_identity,selection_score
from .orchestration import atomic_json,check_budget
from .architecture_guard import ArchitectureViolation


@dataclass(frozen=True)
class PlanningBudget:
    seeds: tuple = (13001,13002,13003,13004,13005)
    sampling: SamplingBudget = SamplingBudget()
    control_points: int = 24
    intervals: int = 32
    max_wall_seconds: float = 1800.
    cpu_threads: int = 1
    boundary_origin: str = 'pivot_zero'
    prediction_dt: float = .002
    mass_refresh_steps: int = 1
    max_guide_step_s: float | None = None
    max_collision_step_s: float | None = None

    def __post_init__(self):
        object.__setattr__(self,'seeds',tuple(self.seeds))
        if not self.seeds or len(set(self.seeds))!=len(self.seeds):raise ValueError('candidate seeds must be distinct')
        if self.control_points<6 or self.intervals<1 or self.max_wall_seconds<=0:raise ValueError('invalid planning budget')
        if type(self.cpu_threads) is not int or not 1<=self.cpu_threads<=min(8,max(1,(os.cpu_count() or 1)-1)):
            raise ValueError('invalid bounded CPU thread budget')
        if self.boundary_origin not in BOUNDARY_ORIGINS:raise ValueError('unknown boundary coordinate origin')
        if self.prediction_dt not in (.0005,.001,.002,.004,.01):raise ValueError('unsupported declared prediction timestep')
        if type(self.mass_refresh_steps) is not int or not 1<=self.mass_refresh_steps<=20:raise ValueError('invalid inertia refresh budget')
        if self.mass_refresh_steps>1 and self.prediction_dt>.002:raise ValueError('inertia refresh requires stable control microstep')
        if 0<self.sampling.guide_steps<3:raise ValueError('main guidance must include at least two nonfinal steps')
        if self.max_guide_step_s is not None and (not np.isfinite(self.max_guide_step_s) or self.max_guide_step_s<=0):
            raise ValueError('invalid maximum guide step')
        if self.max_collision_step_s is not None and (not np.isfinite(self.max_collision_step_s) or self.max_collision_step_s<=0):
            raise ValueError('invalid maximum collision step')


def boundary_codec(robot,snapshot,duration,n=24,origin='pivot_zero',reference_start=None,terminal_policy='zero_derivatives',*,parameter_basis='control',nominal_joint_goal=None):
    d=robot.restore(snapshot);q=robot.Bplus@d.qpos[robot.qpos_ids];v=robot.Bplus@d.qvel[robot.dof_ids]
    # Actual initial state and controller reference memory are distinct.
    # Terminal derivatives are free for tracking; no terminal joint answer.
    reference=np.stack((q,v,np.zeros(17))) if reference_start is None else np.asarray(reference_start)
    if reference.shape!=(3,17) or not np.isfinite(reference).all():raise ValueError('INVALID_REFERENCE_START')
    bc=[Boundary(0,k,tuple(range(17)),tuple(reference[k])) for k in (0,1,2)]
    if terminal_policy=='zero_derivatives':bc += [Boundary(duration,k,tuple(range(17)),(0.,)*17) for k in (1,2)]
    elif terminal_policy!='free':raise ValueError('INVALID_TERMINAL_POLICY')
    if nominal_joint_goal is not None and (np.any(nominal_joint_goal<robot.lower) or np.any(nominal_joint_goal>robot.upper)):
        raise ValueError('NOMINAL_JOINT_GOAL_OUTSIDE_LIMITS')
    codec=BoundaryCodec(n,17,duration,bc,origin=origin,parameter_basis=parameter_basis,nominal_joint_goal=nominal_joint_goal)
    codec.reference_start=reference.copy();codec.reference_from_control_memory=reference_start is not None
    codec.terminal_policy=terminal_policy
    return codec


def task_codec(robot, snapshot, task, n, *, origin='pivot_zero', parameter_basis='control'):
    return boundary_codec(robot, snapshot, task.duration, n, origin, task.reference_start, task.terminal_policy,
                          parameter_basis=parameter_basis,
                          nominal_joint_goal=task.nominal_joint_goal if origin=='joint_endpoints' else None)


def plan(robot,initial,task,checkpoint_path,budget,profile,output,device='cpu',disabled_guide_terms=(),guide_weights=None,physics_backend='eager',collision_aggregation='pair_mean',joint_peak_penalty=False,task_objective='center_squared',planning_margins=None,compiled_full_step=False,*,detailed_diagnostics=False,started_at=None,use_public_hint=True,total_physical_budget=None,physical_coordinate_scale=None,selection_policy='v1',frontend_separate=False,reference_receipt=None,condition_task_view='full_task'):
    """All candidates remain in the denominator, including numerical failures."""
    total_start=time.perf_counter() if started_at is None else started_at
    if reference_receipt is not None:
        total_start-=reference_receipt['equivalent_wall_seconds']
    if selection_policy not in ('v1','pareto_v2','pareto_task_consistent'):
        raise ValueError('Unknown trajectory selection policy')
    if condition_task_view not in ('full_task', 'terminal_pair'):
        raise ValueError('Unknown network task view')
    split_clearance = selection_policy == 'pareto_task_consistent'
    measure_quality = selection_policy != 'v1'
    validation_options = {'measure_quality':True} if measure_quality else {}
    if split_clearance:
        validation_options['split_clearance'] = True
    torch.set_num_threads(budget.cpu_threads);output=Path(output);output.mkdir(parents=True,exist_ok=True)
    model,checkpoint,checkpoint_identity=load_model(checkpoint_path,device)
    if checkpoint['dataset_manifest'].get('boundary_origin','pivot_zero')!=budget.boundary_origin:raise ValueError('BOUNDARY_ORIGIN_MISMATCH')
    if checkpoint.get('update',0)<1 or checkpoint.get('training_config',{}).get('scope')=='SOFTWARE_TEST':raise ValueError('MAIN_PLANNER_REQUIRES_TRAINED_PRIOR')
    if checkpoint['dataset_manifest']['source_kind']!='FF_MODEL_PRIOR':raise ValueError('MAIN_PLANNER_DATA_CLASS_MISMATCH')
    if checkpoint['robot_physical_hash']!=robot.physical_hash:raise ValueError('PLANNING_ROBOT_CONTRACT_MISMATCH')
    if checkpoint['dataset_manifest'].get('terminal_policy','zero_derivatives')!=task.terminal_policy:raise ValueError('CHECKPOINT_TERMINAL_TEMPLATE_MISMATCH')
    parameter_basis=checkpoint['dataset_manifest'].get('parameter_basis','control')
    condition_schema=checkpoint['dataset_manifest'].get('condition_schema',CONDITION_SCHEMA)
    from .model_io import bind_free_coordinates
    from .v2.task_condition import TASK_CONDITION_HYBRID, TASK_CONDITION_SCHEMAS, _terminal_hint_task, bind_public_prior, encode_task
    condition_task = task
    if condition_task_view == 'terminal_pair':
        if condition_schema != TASK_CONDITION_HYBRID:
            raise ValueError('Terminal-pair network view requires the task-consistent V2 checkpoint')
        condition_task = _terminal_hint_task(robot, initial, task)
        if condition_task is None:
            raise ValueError('Terminal-pair network view requires complete targets for both end effectors')
        condition_task = replace(condition_task, intervals=(), reference_start=None, target_force_pulses=(),
                                 nominal_joint_goal=None)
    public_prior = None
    if condition_schema in TASK_CONDITION_SCHEMAS:
        if budget.control_points != 24 or parameter_basis != 'interior_cosine':
            raise ValueError('World-task prior requires the 24-control-point interior-cosine contract')
        codec,checkpoint,hint,public_prior=bind_public_prior(robot,initial,task,checkpoint,use_hint=use_public_hint,
                                                            reference_receipt=reference_receipt)
    else:
        codec=task_codec(robot,initial,task,budget.control_points,origin=budget.boundary_origin,parameter_basis=parameter_basis)
        checkpoint=bind_free_coordinates(checkpoint,task.duration)
    combined_budget = None
    if total_physical_budget is not None:
        from .v2.physical_budget import divide_budget, observed_totals
        proposal = None if public_prior is None else public_prior['endpoint_estimate']
        effective, combined_budget = divide_budget(total_physical_budget,budget.sampling,proposal,frontend_separate=frontend_separate)
        budget = replace(budget, sampling=effective)
    if len(checkpoint['mean'])!=codec.free_dim:raise ValueError('CHECKPOINT_BOUNDARY_TEMPLATE_MISMATCH')
    tree=DifferentiableTree(robot)
    compile_seconds=0.
    if physics_backend=='torchscript':
        from .compiled_physics import compile_tree
        compile_seconds=compile_tree(tree,output/'compiled_tree.pt')['seconds']
    elif physics_backend=='eager_mass_rows':tree.use_momentum_mass_rows=True
    elif physics_backend in ('batched_bodyframe','batched_full_path'):
        tree.use_momentum_mass_rows=True;tree.use_batched_bodyframe_momentum=True
        tree.use_batched_path_physics=physics_backend=='batched_full_path'
    elif physics_backend=='full_state':tree.use_batched_path_physics=True
    elif physics_backend!='eager':raise ValueError('unknown physics backend')
    if physics_backend=='full_state':
        from .propagation import FullStatePropagation
        prop=FullStatePropagation(tree,initial,physics_dt=budget.prediction_dt,target_force_pulses=task.target_force_pulses,mass_refresh_steps=budget.mass_refresh_steps)
    else:
        prop=Propagator(tree,initial,target_force_pulses=task.target_force_pulses)
        if task.reference_start is not None and not np.allclose(
                task.reference_start[:2],np.stack((prop.initial_q,prop.initial_v)),rtol=0,atol=1e-10):
            raise ValueError('REFERENCE_AND_ACTUAL_STATE_REQUIRE_FULL_STATE_BACKEND')
    if physics_backend!='full_state' and budget.prediction_dt!=.002:raise ValueError('PREDICTION_TIMESTEP_REQUIRES_FULL_STATE')
    if physics_backend!='full_state' and budget.mass_refresh_steps!=1:raise ValueError('INERTIA_REFRESH_REQUIRES_FULL_STATE')
    compilation=None
    if compiled_full_step:
        if physics_backend!='full_state':raise ValueError('COMPILED_STEP_REQUIRES_FULL_STATE')
        from .compiled_physics import compile_full_state_step,compile_multirate
        if budget.mass_refresh_steps>1:
            compilation=compile_multirate(prop.predictor,prop.dt,round(prop.predicted_control_period/prop.dt),budget.mass_refresh_steps,round(task.duration/prop.dt),output)
        else:compilation=compile_full_state_step(prop.predictor,prop.dt,output)
        compile_seconds=compilation['seconds']
    geometry=Geometry(robot)
    if budget.sampling.task_metric and physics_backend not in ('eager','eager_mass_rows','batched_bodyframe','batched_full_path'):raise ValueError('TASK_JACOBIAN_REQUIRES_CALIBRATED_BACKEND')
    guide_intervals=budget.intervals
    if budget.max_guide_step_s is not None:
        while task.duration/guide_intervals>budget.max_guide_step_s:
            guide_intervals*=2
    energy=MultiSpaceEnergy(prop,codec,geometry,task,intervals=guide_intervals,collect_task_residual=budget.sampling.task_metric,collision_aggregation=collision_aggregation,joint_peak_penalty=joint_peak_penalty,task_objective=task_objective,planning_margins=planning_margins,max_collision_step_s=budget.max_collision_step_s,motion_quality=budget.sampling.feasibility_first)
    energy.capture_metric_state=budget.sampling.local_metric!='none'
    if guide_weights is not None:
        if set(guide_weights)!=set(energy.weights) or any(not np.isfinite(v) or v<=0 for v in guide_weights.values()):raise ValueError('provide positive weights for all five physical energy terms')
        energy.weights.update(guide_weights)
    if any(name not in energy.weights for name in disabled_guide_terms):raise ValueError('unknown ablation term')
    for name in disabled_guide_terms:energy.weights[name]=0.
    if public_prior is not None:
        tokens=encode_task(robot,initial,condition_task,prop.H.numpy(),hint,public_prior['condition_mode'])
    else:
        tokens=encode_condition(robot,initial,task,prop.H.numpy(),schema=condition_schema)
    condition=normalize_condition(tokens[None],np.zeros((1,len(tokens)),bool),checkpoint,device)
    from .guidance_metric import acceleration_metric
    if physical_coordinate_scale is not None and (not np.isfinite(physical_coordinate_scale) or physical_coordinate_scale <= 0.):
        raise ValueError('Invalid physical coordinate scale')
    guide_scale = checkpoint['scale'] if physical_coordinate_scale is None else np.full(codec.free_dim, physical_coordinate_scale)
    metric=acceleration_metric(codec,guide_scale,robot.spec.planner_acceleration_limits,energy.grid,
                               budget.sampling.acceleration_metric_weight,
                               coordinate_space='control' if budget.sampling.trust_region=='control' else 'normalized')
    start=total_start;records=[];valid=[]
    manifest=dict(budget=asdict(budget),checkpoint=checkpoint_identity,robot_model_hash=robot.model_hash,
                  free_coordinate_schema=checkpoint['dataset_manifest'].get('free_coordinate_schema','physical_position_v1'),
                  duration_scaling=checkpoint.get('duration_scaling'),free_coordinate_factor=checkpoint.get('_free_coordinate_factor',1.),
                  parameter_basis=parameter_basis,
                  candidate_scope='FIXED_SEED_DIAGNOSTIC' if len(budget.seeds)<5 else 'MULTI_NOISE_TASK_EVALUATION',
                  minimum_five_candidate_protocol_met=len(budget.seeds)>=5,
                  robot_physical_hash=robot.physical_hash,scene_hash=robot.scene.identity,geometry_policy_hash=geometry.policy_hash,
                  disabled_guide_terms=list(disabled_guide_terms),independent_validation_terms_disabled=[],cold_start=True,
                  detailed_diagnostics=detailed_diagnostics,
                  guide_weights=energy.weights,
                  collision_aggregation=collision_aggregation,
                  joint_peak_penalty=joint_peak_penalty,
                  task_objective=task_objective,planning_margins=dict(energy.planning_margins),
                  network_condition_schema=condition_schema,external_scene_in_physics_and_validation=True,
                  physics_backend=physics_backend,compiled_full_step=bool(compiled_full_step),compilation=compilation,compile_seconds=compile_seconds,setup_wall_seconds=time.perf_counter()-total_start,
                  guide_grid_points=len(energy.grid),guide_uniform_intervals=guide_intervals,
                  guide_collision_grid_points=len(energy.collision_grid),
                  guidance_metric_condition=float(torch.linalg.cond(metric)),
                  method=('GUIDED_DIFFUSION_ABLATION' if disabled_guide_terms else 'GUIDED_DIFFUSION') if budget.sampling.guide_steps else 'LEARNED_PRIOR_WITHOUT_GUIDANCE')
    manifest['profile']=profile
    manifest['selection_policy']=selection_policy
    if condition_task_view == 'terminal_pair':
        manifest['network_task_view'] = dict(
            name=condition_task_view, condition_tokens_sha256=array_hash(tokens),
            network_timed_poses=[dict(tip=pose.tip, time=pose.time) for pose in condition_task.poses],
            physical_timed_poses=[dict(tip=pose.tip, time=pose.time) for pose in task.poses],
            physical_intervals=[dict(tip=interval.tip, start=interval.start, end=interval.end) for interval in task.intervals],
        )
    if public_prior is not None:
        manifest['public_prior'] = public_prior
        manifest['public_reference_origin_sha256']=hashlib.sha256(codec.offset.tobytes()).hexdigest()
    if combined_budget is not None:
        manifest['total_physical_budget'] = combined_budget
    if physical_coordinate_scale is not None:
        manifest['physical_coordinate_scale'] = physical_coordinate_scale
    manifest['profile_hash']=hashlib.sha256(json.dumps(profile,sort_keys=True).encode()).hexdigest()
    manifest['initial_state_hash']=hashlib.sha256(initial.state.tobytes()).hexdigest()
    atomic_json(output/'planning_manifest.json',manifest)
    np.savez_compressed(output/'initial_state.npz',state=initial.state,mask=initial.mask,model_hash=initial.model_hash)
    for index,seed in enumerate(budget.seeds):
        candidate_start=time.perf_counter()
        folder=output/f'candidate_{index:03d}';folder.mkdir(exist_ok=False)
        record=dict(index=index,seed=seed,status='STARTED',sampled=False,validated=False)
        atomic_json(folder/'candidate.json',record)
        if time.perf_counter()-start>=budget.max_wall_seconds:
            record.update(status='NOT_RUN_BUDGET_EXHAUSTED');records.append(record);atomic_json(folder/'candidate.json',record);continue
        try:
            energy_calls=0
            query_counters=dict(completed_energy_evaluations=0,mass_evaluations=0,support_pair_evaluations=0,broadphase_pair_evaluations=0,
                                full_energy_gradients=0,task_jacobian_rows=0,autograd_engine_calls=0,
                                local_metric_refreshes=0,local_metric_native_states=0,local_metric_collision_gradient_calls=0)
            def observe(kind,value):
                if kind=='initial':
                    record['initial_noise_hash']=hashlib.sha256(value.tobytes()).hexdigest()
                    if detailed_diagnostics:
                        np.save(folder/'initial_noise.npy',value)
                elif kind=='before_step':
                    if detailed_diagnostics:
                        np.savez_compressed(folder/'current_step.npz',input=value['input'],index=value['index'],noise_level=value['noise_level'])
                else:
                    updates=value['updates']
                    if updates and updates[0].get('task_metric'):
                        rows=updates[0]['task_metric']['residual_dimension'];query_counters['task_jacobian_rows']+=rows
                        query_counters['autograd_engine_calls']+=int(np.ceil(rows/budget.sampling.jacobian_batch_size))
                    if updates and updates[0].get('local_metric'):
                        local=updates[0]['local_metric']
                        query_counters['local_metric_native_states']+=local['native_pose_states']
                        query_counters['local_metric_collision_gradient_calls']+=local['collision_rows']
                    if detailed_diagnostics:
                        arrays={k:v for k,v in value.items() if isinstance(v,np.ndarray)}
                        np.savez_compressed(folder/f'step_{value["index"]:03d}.npz',**arrays)
                        atomic_json(folder/f'step_{value["index"]:03d}.json',{k:v for k,v in value.items() if k not in arrays})
            def checked_energy(z):
                nonlocal energy_calls
                check_budget()
                if time.perf_counter()-start>budget.max_wall_seconds:raise RuntimeError('PLANNING_WALL_BUDGET_EXHAUSTED')
                if combined_budget is not None and energy_calls >= combined_budget['backend_allowance']['energy_evaluations']:
                    raise RuntimeError('PLANNING_PHYSICAL_COST_BUDGET_EXHAUSTED')
                energy_calls+=1
                terms=energy.evaluate(z);checked_energy.diagnostics=energy.last_diagnostics
                checked_energy.task_residual=energy.last_task_residual
                query_counters['completed_energy_evaluations']+=1
                for key in ('mass_evaluations','support_pair_evaluations','broadphase_pair_evaluations'):query_counters[key]+=energy.last_diagnostics[key]
                return terms
            def local_metric():
                from .guidance_metric import instantaneous_task_metric
                return instantaneous_task_metric(robot,codec,guide_scale,task,energy.collision_grid,energy.last_metric_qpos,
                    task_weight=energy.weights['task'],task_fraction=energy.planning_margins['task_tolerance_fraction'],task_objective=energy.task_objective,
                    geometry=geometry,collision_weight=energy.weights['collision'],buffer=energy.buffer,collision_aggregation=energy.collision_aggregation)
            def count_query(key):
                query_counters[key]+=1
                if key=='full_energy_gradients':
                    query_counters['autograd_engine_calls']+=1
            checked_energy.weights=energy.weights
            actual_inputs=[]
            hook=model.register_forward_pre_hook(lambda model,args:actual_inputs.append(args[0].detach().cpu().numpy().copy()))
            try:
                result=sample(model,condition,codec.free_dim,seed,budget.sampling,checked_energy,checkpoint['mean'],checkpoint['scale'],observer=observe,
                              control_jacobian=torch.tensor(codec.N*checkpoint['scale'][None,:],dtype=torch.float64),audit_inactive_energy=detailed_diagnostics and not budget.sampling.feasibility_first,metric=metric,
                              metric_callback=local_metric if budget.sampling.local_metric!='none' else None,
                              physical_coordinate_scale=physical_coordinate_scale,count_query=count_query)
            finally:
                hook.remove();record['observed_network_calls']=len(actual_inputs)
                record['physical_energy_evaluations']=energy_calls
                record['query_counters']=query_counters
                if combined_budget is not None:
                    record['total_physical_counts'] = observed_totals(combined_budget, dict(energy_evaluations=energy_calls,
                        gradient_evaluations=query_counters['full_energy_gradients'], local_metric_refreshes=query_counters['local_metric_refreshes']))
                if detailed_diagnostics and actual_inputs:
                    np.save(folder/'observed_network_inputs.npy',np.stack(actual_inputs))
            if len(actual_inputs)!=budget.sampling.steps:raise RuntimeError('ACTUAL_NETWORK_CALL_COUNT_MISMATCH')
            for i in range(1,len(actual_inputs)):
                if not np.array_equal(actual_inputs[i][0],result['trace'][i-1]['output']):raise RuntimeError('NETWORK_DID_NOT_CONSUME_GUIDED_CHAIN')
            trace=result['trace']
            accepted_updates=[update for row in trace for update in row['updates'] if update['accepted']]
            record.update(network_consumed_each_ddim_output=True,guided_updates_accepted=len(accepted_updates),
                          nonfinal_guided_steps_consumed=sum(
                              any(update['accepted'] for update in row['updates'])
                              and row.get('intervention_changed', not np.array_equal(row['clean'].astype(np.float32),row['guided'].astype(np.float32)))
                              and row['clean_to_next_state_gain']!=0
                              for row in trace[:-1]))
            if budget.sampling.feasibility_first:
                record['prior_pullback_fraction_by_step'] = [row.get('prior_pullback_fraction') for row in trace]
                record['guided_noise_steps'] = [row['index'] for row in trace if row['active']]
                record['guidance_priority_counts'] = {
                    merit: sum(update['priority_merit']==merit for row in trace for update in row['updates'])
                    for merit in ('feasibility','quality')
                }
            if accepted_updates:
                record['first_accepted_guide_terms']=accepted_updates[0]['terms_after']
                record['last_accepted_guide_terms']=accepted_updates[-1]['terms_after']
                record['last_accepted_term_gradient_balance']=accepted_updates[-1]['term_gradient_balance']
                record['accepted_control_space_updates']=sum(update['trust_region']=='control' for update in accepted_updates)
                record['accepted_conflict_adjusted_updates']=sum(update['constraint_conflict_adjusted'] for update in accepted_updates)
            candidate=Candidate(codec.decode(result['free']),task.duration,seed)
            if detailed_diagnostics:
                trace_arrays={name:np.stack([row[name] for row in trace]) for name in ('input','clean','guided','output')}
                np.savez_compressed(folder/'denoising.npz',**trace_arrays)
                atomic_json(folder/'denoising.json',[{k:v for k,v in row.items() if k not in trace_arrays} for row in trace])
            np.savez_compressed(folder/'candidate.npz',control=candidate.control,free=result['free'],duration=candidate.duration,seed=seed,
                                initial_state=initial.state,mask=initial.mask,model_hash=initial.model_hash)
            record.update(sampled=True,network_calls=result['network_calls'],initial_noise_hash=result['initial_noise_hash'],
                          ddim_noise_levels=[row['noise_level'] for row in trace],
                          post_sampling_trajectory_repair_calls=result['post_sampling_trajectory_repair_calls'],identity=candidate.identity)
            report=validate(candidate,initial,task,prop,codec,geometry,profile,**validation_options)
            record['validation_elapsed_seconds']=time.perf_counter()-start
            atomic_json(folder/'validation.json',report);record.update(validated=True,status=report['status'],validation=report)
            # Validation belongs to total planning time. Preserve its physical
            # verdict, but never select a result obtained after the wall cap.
            if time.perf_counter()-start>budget.max_wall_seconds:raise RuntimeError('PLANNING_WALL_BUDGET_EXHAUSTED_DURING_VALIDATION')
            if report['status']=='PLAN_VALID':
                score=selection_score(report,task)
                record['selection_score']=score
                # Save low-rate model prediction only; native execution is separate.
                grid=np.unique(np.r_[np.linspace(0,task.duration,65),[p.time for p in task.poses],
                                     [time for p in task.intervals for time in (p.start,p.end)]])
                xs,vs=prop.native_rollout(codec,result['free'],64,grid)
                np.savez_compressed(folder/'prediction.npz',time=grid,qpos=xs,qvel=vs,q=codec.evaluate(result['free'],grid),
                                    qd=codec.evaluate(result['free'],grid,1),qdd=codec.evaluate(result['free'],grid,2))
                valid.append((score,index,candidate))
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as error:
            if isinstance(error,ArchitectureViolation):raise
            import traceback
            (folder/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
            record.update(status='FAILED_NUMERICAL' if 'BUDGET' not in str(error) else 'INCOMPLETE_BUDGET',error=str(error))
        record['candidate_wall_seconds']=time.perf_counter()-candidate_start
        record['elapsed_seconds']=time.perf_counter()-start
        record['cumulative_wall_seconds']=record['elapsed_seconds']
        records.append(record);atomic_json(folder/'candidate.json',record)
        atomic_json(output/'progress.json',dict(completed=len(records),requested=len(budget.seeds),valid=len(valid)))
        print(json.dumps(dict(candidate=index,seed=seed,status=record['status'],elapsed_seconds=record['elapsed_seconds'])),flush=True)
    valid.sort(key=lambda value:(value[0],value[1]))
    ranking = None
    selected_index = valid[0][1] if valid else None
    if measure_quality:
        from .v2.ranking import rank
        ranking = rank(records, task, split_clearance=split_clearance)
        selected_index = ranking['selected_index']
    selected=next((candidate for _, index, candidate in valid if index==selected_index),None)
    result=dict(status='PLAN_VALID' if selected is not None else 'NO_VALID_CANDIDATE',requested_candidates=len(budget.seeds),
                sampled=sum(r['sampled'] for r in records),valid=len(valid),records=records,selected_index=selected_index,
                selection=('lowest fixed normalized task error plus nominal torque ratio among read-only valid candidates'
                           if selection_policy=='v1' else selection_policy),
                wall_seconds=time.perf_counter()-start,repair_calls=0)
    if ranking is not None:
        result.update(ranking)
    atomic_json(output/'planning_result.json',result)
    return selected,result
