"""C/D comparison entry: explicit post-optimization, never a main fallback.

Uses the same public problem, full variable codec, physics and read-only
validator. Main A and no-guide B remain separate `plan` invocations. Running
this module establishes no learning-benefit claim.
"""
from dataclasses import asdict, replace
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from ..api import task_codec
from ..contracts import Candidate
from ..diffusion import LOW_NOISE_SIGMA, build_guidance_step, sample, sampling_schedule
from ..model_io import bind_free_coordinates, load_model, normalize_condition
from ..conditioning import CONDITION_SCHEMA, encode_condition
from ..problem_io import load_problem, planning_config
from ..physics import DifferentiableTree, tensor
from ..propagation import Propagator
from ..geometry import Geometry
from ..costs import MultiSpaceEnergy
from ..guidance_metric import acceleration_metric, instantaneous_task_metric, residual_jacobian
from ..validation import validate,selection_score
from ..orchestration import atomic_json, check_budget
from ..architecture_guard import ArchitectureViolation, LegacySentinel
from ..v2.hints import _fixed_base, estimate_endpoint, reference_controls, terminal_pair
from ..v2.physical_budget import divide_budget, observed_totals
from ..v2.task_condition import (EndpointHint, TASK_CONDITION_SCHEMAS, bind_public_prior,
                                 cached_public_reference, encode_task, residual_codec)


V2_NONLEARNED = ('V2_FIXED_QUINTIC', 'V2_RANDOM_SPLINE', 'V2_FLOATING_MULTIMODE')


class PhysicsBudgetExhausted(RuntimeError):
    pass


def optimize(initial, objective, metric, control_jacobian, sampling, limits, progress=None):
    """Bounded optimizer used ONLY by comparison C/D, explicitly after sampling."""
    x=tensor(initial);trace=[];factor=None;calls=0;jacobians=0;gradients=0
    def evaluate(value):
        nonlocal calls
        check_budget()
        if calls>=limits['energy_evaluations']:raise PhysicsBudgetExhausted('BASELINE_ENERGY_BUDGET_EXHAUSTED')
        calls+=1
        return objective(value)
    try:
        for index in range(limits['gradient_evaluations']):
            variable=x.detach().requires_grad_();terms=evaluate(variable)
            if index % sampling.updates_per_step==0:
                if jacobians>=limits['jacobian_refreshes']:raise PhysicsBudgetExhausted('BASELINE_JACOBIAN_BUDGET_EXHAUSTED')
                J=residual_jacobian(objective.task_residual,variable,batch_size=sampling.jacobian_batch_size)
                factor=torch.linalg.cholesky(metric+J.T@J);jacobians+=1
            gradient=torch.autograd.grad(terms['total'],variable)[0];gradients+=1
            if not torch.isfinite(gradient).all() or not torch.isfinite(terms['total']):raise ValueError('NONFINITE_BASELINE_GRADIENT')
            direction=torch.cholesky_solve(gradient[:,None],factor).squeeze(1)
            coefficient=sampling.step_size
            if sampling.step_rule=='polyak':coefficient*=max(float(terms['total'].detach()),0.)/max(float(gradient@direction),1e-30)
            if sampling.max_step_coefficient is not None:coefficient=min(coefficient,sampling.max_step_coefficient)
            delta=coefficient*direction
            delta*=min(1.,sampling.max_update_norm/max(float(torch.linalg.vector_norm(delta)),1e-30))
            delta*=min(1.,sampling.max_control_change/max(float(torch.max(abs(control_jacobian@delta))),1e-30))
            accepted=False;before=float(terms['total'].detach());after=before
            for trial in range(sampling.line_trials):
                proposal=(x-(2.**(-trial))*delta).detach()
                with torch.no_grad():after_terms=evaluate(proposal)
                value=float(after_terms['total'])
                if np.isfinite(value) and value<=before:x=proposal;after=value;accepted=True;break
            trace.append(dict(index=index,accepted=accepted,before=before,after=after,trials=trial+1,
                              gradient_norm=float(torch.linalg.vector_norm(gradient)),step_coefficient=coefficient,
                              terms={k:float(v.detach()) for k,v in terms.items()}))
            if progress:progress(x.numpy(),trace)
    except PhysicsBudgetExhausted as error:
        return x.numpy(),dict(status='INCOMPLETE_PHYSICS_BUDGET',error=str(error),trace=trace,energy_evaluations=calls,gradient_evaluations=gradients,jacobian_refreshes=jacobians)
    return x.numpy(),dict(status='FINISHED',trace=trace,energy_evaluations=calls,gradient_evaluations=gradients,jacobian_refreshes=jacobians)


def nonlearned_initial(codec,q0,joint_ranges,seed,index):
    """Several public smooth initializations; no targets solved or paths read."""
    rng=np.random.default_rng(seed);u=np.linspace(0,1,codec.n)
    amplitude=(0.,.025,.05,.1,.2)[index%5]
    controls=np.tile(q0,(codec.n,1))
    for frequency in range(1,5):
        controls+=amplitude*np.asarray(joint_ranges)*rng.normal(size=codec.dof)*np.sin(np.pi*frequency*u)[:,None]/frequency**2
    # Only the common analytic boundary is projected; all task DOFs stay free.
    return (controls.ravel()-codec.offset)@codec.N


def quintic_initial(codec, goal, lower, upper, seed, index):
    """Fit a public rest-to-rest interpolation, optionally perturbed inside."""
    from ..data import _joint_pair_control, _quintic_step

    if codec.terminal_policy != 'zero_derivatives' or np.any(codec.reference_start[1:]):
        raise ValueError('QUINTIC_BASELINE_REQUIRES_REST_TO_REST')
    start = codec.reference_start[0]
    midpoint = None
    if index:
        rng = np.random.default_rng(seed)
        phase = rng.uniform(.35, .65)
        center = start + _quintic_step(phase) * (goal - start)
        offset = rng.uniform(-.025, .025, codec.dof)
        midpoint = (phase, np.clip(center + offset, lower, upper))
    return codec.encode(_joint_pair_control(start, goal, codec.n, midpoint))


def v2_initial(codec, robot, method, prior, seed, index):
    from ..data import _joint_pair_control, _quintic_step
    q0 = codec.reference_start[0]
    estimate = prior.get('endpoint_estimate')
    if prior.get('shared_reference_initializer'):
        public_hint = EndpointHint.from_estimate(estimate) if estimate is not None else None
        goal = q0 if public_hint is None else public_hint.goal
        if method == 'V2_FIXED_QUINTIC':
            goal = np.asarray(prior['fixed']['goal'])
            return quintic_initial(codec, goal, robot.lower, robot.upper, seed, index), 'fixed_base_quintic'
        mode = ('synchronous','continuum_first','rigid_first')[index % 3]
        control = reference_controls(codec, q0, goal, mode)
        phase = np.arange(1, codec.n-5)[:,None]/(codec.n-5)
        waves = np.cos(np.pi*phase*np.arange(3))
        shape = np.sin(np.pi*phase)**3 * (waves @ np.random.default_rng(seed).normal(size=(3,17)))
        shape *= prior['mode_amplitude_rad'] / max(float(np.max(np.abs(shape))), 1e-12)
        control[3:-3] = np.clip(control[3:-3]+shape, robot.lower, robot.upper)
        return codec.encode(control), mode
    if method == 'V2_FLOATING_MULTIMODE':
        choices = sorted((item for item in estimate['hypotheses'] if item['joint_clearance_rad'] >= -1.e-10),
                         key=lambda item: item['loss'])
        # Each reference type appears at most once in the candidate pool.
        distinct = {}
        for row in choices:
            distinct.setdefault(row['path_type'], row)
        if distinct:
            modes = list(distinct.values())
            selected = modes[index % len(modes)]
            reaction = selected['reaction_rad']
            controls = reference_controls(codec, q0, np.asarray(selected['goal']), selected['path_type'],
                                          None if reaction is None else np.asarray(reaction))
            return codec.encode(controls), selected['path_type']
    goal = np.asarray(prior['fixed']['goal'])
    if method == 'V2_FIXED_QUINTIC':
        return quintic_initial(codec, goal, robot.lower, robot.upper, seed, index), 'fixed_base_quintic'
    rng = np.random.default_rng(seed)
    phase = float(rng.uniform(.25, .75))
    middle = q0 + _quintic_step(phase)*(goal-q0) + rng.uniform(-.16, .16, codec.dof)
    control = _joint_pair_control(q0, goal, codec.n, (phase, np.clip(middle, robot.lower, robot.upper)))
    free = (control.reshape(-1)-codec.offset) @ codec.N
    return free, 'fixed_base_random_midpoint'


def optimize_matched(initial, guide_step, stages, counts, *, count_on_completion=True):
    """Apply the denoiser's physical steps serially after candidate generation."""
    value = tensor(initial)
    trace = []
    gradients = 0
    for index, noise_level, sigma in stages:
        value, updates, _ = guide_step(value, index, sigma)
        gradients += len(updates)
        if count_on_completion:
            counts['full_energy_gradients'] += len(updates)
            counts['autograd_engine_calls'] += len(updates)
        trace.append(dict(index=index, noise_level=noise_level, updates=updates))
    return value.detach().numpy(), dict(
        status='FINISHED', trace=trace, gradient_evaluations=gradients,
        energy_evaluations=counts['completed_energy_evaluations'],
        local_metric_refreshes=counts['local_metric_refreshes'],
    )


def run_guarded(output, config_path, config, planning, *, started_at=None):
    """Give CLI baselines the same tracing and public-data audit as CLI plan."""
    task_path = Path(config['task'])
    submitted = json.loads(task_path.read_text(encoding='utf-8-sig'))
    allowed = [config_path, config['planning_config'], task_path, planning['profile']]
    snapshot_file = submitted.get('initial', {}).get('snapshot_file')
    if snapshot_file is not None:
        allowed.append(task_path.parent / snapshot_file)
    if config['method'] == 'D_POST_OPTIMIZATION':
        checkpoint = Path(planning['checkpoint'])
        allowed.extend((checkpoint, checkpoint.with_suffix('.identity.json')))
    if planning.get('public_hint_receipt') is not None:
        allowed.append(planning['public_hint_receipt']['path'])
    audit = LegacySentinel(allowed_data_reads=allowed, output_directory=output,
                           call_backend=planning.get('call_audit_backend', 'profile'), allow_comparison=True)
    try:
        with audit:
            return run(output, config, started_at=started_at)
    finally:
        atomic_json(output / 'architecture_sentinel.json', audit.report())


def run(output,config,*,started_at=None):
    output=Path(output);start=time.perf_counter() if started_at is None else started_at
    method=config['method']
    if method not in ('C_NONLEARNED','D_POST_OPTIMIZATION',*V2_NONLEARNED):raise ValueError('Invalid comparison method')
    planning,budget=planning_config(config['planning_config'])
    selection_policy = planning.get('selection_policy', 'v1')
    if selection_policy not in ('v1', 'pareto_v2','pareto_task_consistent'):
        raise ValueError('Unknown comparison trajectory selection policy')
    split_clearance = selection_policy == 'pareto_task_consistent'
    measure_quality = selection_policy != 'v1'
    validation_options = {'measure_quality':True} if measure_quality else {}
    if split_clearance:
        validation_options['split_clearance'] = True
    torch.set_num_threads(budget.cpu_threads)
    sampling = budget.sampling
    r,snapshot,task,problem=load_problem(config['task']);profile=json.loads(Path(planning['profile']).read_text(encoding='utf-8-sig'))
    reference = None
    if planning.get('public_hint_receipt') is not None:
        reference = cached_public_reference(planning['public_hint_receipt'], config['task'])
        start -= reference['equivalent_wall_seconds']
    model=None;identity={};condition=None
    condition_schema = CONDITION_SCHEMA
    if method=='D_POST_OPTIMIZATION':
        model,checkpoint,identity=load_model(planning['checkpoint'],planning.get('device','cpu'))
        dataset=checkpoint['dataset_manifest']
        condition_schema=dataset.get('condition_schema', CONDITION_SCHEMA)
    v2=condition_schema in TASK_CONDITION_SCHEMAS or method in V2_NONLEARNED
    public_prior=None
    combined_budget=None
    if v2:
        if budget.boundary_origin != 'initial_position' or budget.control_points != 24 or not sampling.feasibility_first:
            raise ValueError('V2 comparison requires the full 24-control-point feasibility-priority planner')
        if model is not None:
            codec,checkpoint,hint,public_prior=bind_public_prior(r,snapshot,task,checkpoint,use_hint=planning.get('use_public_hint',True),
                                                                reference_receipt=reference)
        elif reference is not None:
            expected = 'PRIMARY' if method=='V2_FLOATING_MULTIMODE' else 'H0'
            if reference['strategy'] != expected:
                raise ValueError('Nonlearning baseline received a different public reference strategy')
            estimate = reference['estimate']
            hint = EndpointHint.from_estimate(estimate) if estimate is not None else None
            codec = residual_codec(r,snapshot,task,hint)
            public_prior=dict(endpoint_estimate=estimate,fixed=reference['fixed'],condition_mode='public_initializer',
                              mode_amplitude_rad=planning['nonlearned_mode_amplitude_rad'],shared_reference_initializer=True,
                              reference_receipt_sha256=reference['receipt_sha256'],
                              equivalent_frontend_seconds=reference['equivalent_wall_seconds'])
        else:
            codec=task_codec(r,snapshot,task,24,origin='initial_position',parameter_basis='interior_cosine')
            poses=terminal_pair(task)
            if method=='V2_FLOATING_MULTIMODE':
                estimate=estimate_endpoint(r,snapshot,task,**planning['public_endpoint_parameters'])
                fixed=estimate['fixed']
            else:
                estimate=None
                fixed=_fixed_base(r,snapshot,poses,None)
            public_prior=dict(endpoint_estimate=estimate,fixed=fixed,condition_mode='public_initializer')
        if planning.get('total_physical_budget') != config['physical_budget']:
            raise ValueError('V2 comparison must declare the same total physical cap as the planner')
        sampling,combined_budget=divide_budget(config['physical_budget'],sampling,public_prior['endpoint_estimate'],
                                               frontend_separate=planning.get('frontend_separate',False))
        budget=replace(budget,sampling=sampling)
    matched = sampling.local_metric == 'instantaneous_multispace'
    if not matched and not sampling.task_metric:
        raise ValueError('comparison requires a calibrated task metric')
    limits=config['physical_budget']
    gradients = sampling.guide_steps * sampling.updates_per_step
    expected = dict(energy_evaluations=gradients * (1 + sampling.line_trials), gradient_evaluations=gradients)
    if matched:
        expected['local_metric_refreshes'] = sampling.guide_steps
        if planning.get('detailed_diagnostics') or planning.get('disabled_guide_terms'):
            raise ValueError('matched baseline requires the normal guided physical objective')
        if v2:
            if sampling.trust_region != 'control' or sampling.guide_steps < 3:
                raise ValueError('V2 comparison requires control-space guidance and its declared update budget')
            stages = [(index, 0, 0.) for index in range(sampling.guide_steps)]
            optimizer_scale = float(planning['physical_coordinate_scale'])
        else:
            alpha, nodes = sampling_schedule(sampling)
            stages = [(index, int(node), float(torch.sqrt(1 - alpha[node])))
                      for index, node in enumerate(nodes) if index >= sampling.steps - sampling.guide_steps]
            if (not stages or sampling.trust_region != 'late_control' or
                any(sigma > LOW_NOISE_SIGMA for _, _, sigma in stages)):
                raise ValueError('MATCHED_BASELINE_REQUIRES_CONTROL_SPACE_GUIDANCE')
            optimizer_scale = float(config['optimizer_coordinate_scale'])
        if not np.isfinite(optimizer_scale) or optimizer_scale <= 0:
            raise ValueError('invalid common physical coordinate scale')
        parameter_basis = config['parameter_basis']
        if v2 and parameter_basis != 'interior_cosine':
            raise ValueError('V2 comparison requires the interior-cosine coordinates')
        if not v2 and budget.boundary_origin != 'joint_endpoints':
            raise ValueError('QUINTIC_BASELINE_REQUIRES_PUBLIC_JOINT_ENDPOINTS')
    else:
        expected['energy_evaluations'] += sampling.steps - sampling.guide_steps
        expected['jacobian_refreshes'] = sampling.guide_steps
        parameter_basis = 'control'
    if v2:
        limits=expected
    elif limits!=expected:raise ValueError('comparison physical caps must match the declared A worst-case budget')
    if method=='D_POST_OPTIMIZATION':
        if dataset.get('boundary_origin','pivot_zero')!=budget.boundary_origin:raise ValueError('BOUNDARY_ORIGIN_MISMATCH')
        if checkpoint['robot_physical_hash']!=r.physical_hash or dataset.get('terminal_policy','zero_derivatives')!=task.terminal_policy:
            raise ValueError('BASELINE_MODEL_CONTRACT_MISMATCH')
        checkpoint_basis = dataset.get('parameter_basis','control')
        if matched and parameter_basis != checkpoint_basis:
            raise ValueError('BASELINE_PARAMETER_BASIS_MISMATCH')
        parameter_basis = checkpoint_basis
        if not v2:
            checkpoint = bind_free_coordinates(checkpoint,task.duration)
        if matched and not v2 and not np.isclose(optimizer_scale, np.linalg.norm(checkpoint['scale']) / np.sqrt(len(checkpoint['scale'])), rtol=1e-13, atol=0.):
            raise ValueError('MATCHED_BASELINE_COORDINATE_SCALE_DIFFERS_FROM_GUIDANCE')
    if not v2:
        codec = task_codec(r,snapshot,task,budget.control_points,origin=budget.boundary_origin,parameter_basis=parameter_basis)
    if model is not None and len(checkpoint['mean']) != codec.free_dim:
        raise ValueError('BASELINE_MODEL_CONTRACT_MISMATCH')
    if matched:
        mean_array = np.zeros(codec.free_dim)
        scale_array = np.full(codec.free_dim, optimizer_scale)
    elif model is not None:
        mean_array = checkpoint['mean']
        scale_array = checkpoint['scale']
    else:
        # C uses physical free coordinates, without reading a checkpoint or
        # borrowing statistics from TRAIN. The orthonormal boundary basis is
        # still full rank and the physical control-change cap remains identical.
        mean_array=np.zeros(codec.free_dim);scale_array=np.ones(codec.free_dim)
    tree=DifferentiableTree(r)
    if planning.get('physics_backend','eager')=='eager_mass_rows':tree.use_momentum_mass_rows=True
    elif planning.get('physics_backend') in ('batched_bodyframe','batched_full_path'):
        tree.use_momentum_mass_rows=True;tree.use_batched_bodyframe_momentum=True
        tree.use_batched_path_physics=planning.get('physics_backend')=='batched_full_path'
    elif planning.get('physics_backend','eager')!='eager':raise ValueError('uncalibrated comparison backend')
    prop=Propagator(tree,snapshot,target_force_pulses=task.target_force_pulses);geometry=Geometry(r)
    intervals = budget.intervals
    if budget.max_guide_step_s is not None:
        while task.duration / intervals > budget.max_guide_step_s:
            intervals *= 2
    energy=MultiSpaceEnergy(prop,codec,geometry,task,intervals,collect_task_residual=sampling.task_metric,
        collision_aggregation=planning.get('collision_aggregation','pair_mean'),joint_peak_penalty=planning.get('joint_peak_penalty',False),
        task_objective=planning.get('task_objective','center_squared'),planning_margins=planning.get('planning_margins'),
        max_collision_step_s=budget.max_collision_step_s,motion_quality=sampling.feasibility_first)
    energy.capture_metric_state = matched
    energy.weights.update(planning.get('guide_weights',{}))
    mean=tensor(mean_array);scale=tensor(scale_array)
    metric=acceleration_metric(codec,scale_array,r.spec.planner_acceleration_limits,energy.grid,budget.sampling.acceleration_metric_weight,
                               coordinate_space='control' if v2 else 'normalized')
    jac=tensor(codec.N*scale_array[None,:])
    if method=='D_POST_OPTIMIZATION':
        if v2:
            tokens=encode_task(r,snapshot,task,prop.H.numpy(),hint,public_prior['condition_mode'])
        else:
            tokens=encode_condition(r,snapshot,task,prop.H.numpy(),schema=condition_schema)
        condition=normalize_condition(tokens[None],np.zeros((1,len(tokens)),bool),checkpoint,planning.get('device','cpu'))
        unguided = replace(sampling, guide_steps=0, task_metric=False, local_metric='none')
    atomic_json(output/'submitted_problem.json',problem)
    problem=dict(problem,initial={'snapshot_file':'initial_state.npz'})
    atomic_json(output/'problem.json',problem)
    np.savez_compressed(output/'initial_state.npz',state=snapshot.state,mask=snapshot.mask,model_hash=snapshot.model_hash)
    manifest=dict(method=method,comparison_only=True,budget=asdict(budget),physical_budget=limits,
        checkpoint=identity,shared_train_scaler=method=='D_POST_OPTIMIZATION',learned_network_used=method=='D_POST_OPTIMIZATION',profile=profile,
        free_coordinate_scaling='TRAIN_ONLY_DIAGONAL' if method=='D_POST_OPTIMIZATION' else 'PHYSICAL_ORTHONORMAL_FREE_COORDINATES',
        free_coordinate_schema=checkpoint['dataset_manifest'].get('free_coordinate_schema','physical_position_v1') if method=='D_POST_OPTIMIZATION' else 'physical_position_v1',
        parameter_basis=parameter_basis,network_condition_schema=condition_schema if model is not None else None,
        post_optimization_coordinates='COMMON_CONTROL_METRIC' if matched else 'LEGACY_TASK_JACOBIAN_METRIC',
        optimizer_coordinate_scale=optimizer_scale if matched else None,
        guide_grid_points=len(energy.grid),guide_uniform_intervals=intervals,guide_collision_grid_points=len(energy.collision_grid),
        geometry_policy_hash=geometry.policy_hash,initial_state_hash=hashlib.sha256(snapshot.state.tobytes()).hexdigest(),
        guide_weights=energy.weights,collision_aggregation=energy.collision_aggregation,joint_peak_penalty=energy.joint_peak_penalty,task_objective=energy.task_objective,planning_margins=dict(energy.planning_margins),physics_backend=planning.get('physics_backend','eager'),
        robot_model_hash=r.model_hash,robot_physical_hash=r.physical_hash,scene_hash=r.scene.identity,
        timing_includes_setup_and_network=True,learning_benefit_status='NOT_RUN')
    if v2:
        manifest.update(public_prior=public_prior,total_physical_budget=combined_budget,physical_coordinate_scale=optimizer_scale)
        manifest['public_reference_origin_sha256']=hashlib.sha256(codec.offset.tobytes()).hexdigest()
    manifest['selection_policy']=selection_policy
    atomic_json(output/'planning_manifest.json',manifest)
    records=[];valid=[]
    for index,seed in enumerate(budget.seeds):
        folder=output/f'candidate_{index:03d}';folder.mkdir();candidate_start=time.perf_counter()
        row=dict(index=index,seed=seed,status='NOT_RUN',sampled=False,validated=False,observed_network_calls=0)
        atomic_json(folder/'candidate.json',row)
        if time.perf_counter()-start>=budget.max_wall_seconds:
            row['status']='NOT_RUN_BUDGET_EXHAUSTED';records.append(row);atomic_json(folder/'candidate.json',row);continue
        counts=dict(attempted_energy_evaluations=0,completed_energy_evaluations=0,mass_evaluations=0,
                    support_pair_evaluations=0,broadphase_pair_evaluations=0,full_energy_gradients=0,autograd_engine_calls=0,
                    local_metric_refreshes=0,local_metric_native_states=0,local_metric_collision_gradient_calls=0)
        def checked_energy(z):
            check_budget()
            if time.perf_counter()-start>budget.max_wall_seconds:raise RuntimeError('BASELINE_WALL_BUDGET_EXHAUSTED')
            if counts['attempted_energy_evaluations'] >= limits['energy_evaluations']:
                raise PhysicsBudgetExhausted('BASELINE_ENERGY_BUDGET_EXHAUSTED')
            counts['attempted_energy_evaluations']+=1
            terms=energy.evaluate(z)
            checked_energy.diagnostics = energy.last_diagnostics
            counts['completed_energy_evaluations']+=1
            for key in ('mass_evaluations','support_pair_evaluations','broadphase_pair_evaluations'):counts[key]+=energy.last_diagnostics[key]
            return terms
        checked_energy.weights = energy.weights
        def objective(x):
            terms = checked_energy(mean + scale * x)
            objective.task_residual = energy.last_task_residual
            return terms
        def local_metric():
            if counts['local_metric_refreshes'] >= limits['local_metric_refreshes']:
                raise PhysicsBudgetExhausted('BASELINE_LOCAL_METRIC_BUDGET_EXHAUSTED')
            counts['local_metric_refreshes'] += 1
            addition, detail = instantaneous_task_metric(r,codec,scale_array,task,energy.collision_grid,energy.last_metric_qpos,
                task_weight=energy.weights['task'],task_fraction=energy.planning_margins['task_tolerance_fraction'],task_objective=energy.task_objective,
                geometry=geometry,collision_weight=energy.weights['collision'],buffer=energy.buffer,collision_aggregation=energy.collision_aggregation)
            counts['local_metric_native_states'] += detail['native_pose_states']
            counts['local_metric_collision_gradient_calls'] += detail['collision_rows']
            return addition, detail
        def progress(x,trace):
            np.savez_compressed(folder/'optimization_partial.npz',normalized_free=x)
            atomic_json(folder/'optimization.json',trace)
        def count_query(key):
            if key == 'full_energy_gradients':
                counts[key]+=1
                counts['autograd_engine_calls']+=1
        try:
            if method=='D_POST_OPTIMIZATION':
                actual=[];hook=model.register_forward_pre_hook(lambda model,args:actual.append(args[0].detach().cpu().numpy().copy()))
                try:
                    naked=sample(model,condition,codec.free_dim,seed,unguided,mean=checkpoint['mean'],scale=checkpoint['scale'])
                finally:
                    hook.remove();row['observed_network_calls']=len(actual)
                if len(actual) != sampling.steps or any(
                    not np.array_equal(values[0], step['input']) for values, step in zip(actual, naked['trace'])
                ):
                    raise RuntimeError('BASELINE_NETWORK_CALL_OR_INPUT_MISMATCH')
                z = naked['free']
                row.update(initial_noise_hash=naked['initial_noise_hash'],
                           ddim_noise_levels=[step['noise_level'] for step in naked['trace']],
                           initializer='UNGUIDED_DDIM')
            elif v2:
                z, initializer = v2_initial(codec,r,method,public_prior,seed,index)
                row['initializer'] = initializer
            elif matched:
                z = quintic_initial(codec,task.nominal_joint_goal,r.lower,r.upper,seed,index)
                row['initializer'] = 'QUINTIC' if index == 0 else 'QUINTIC_WITH_MIDPOINT_PERTURBATION'
            else:
                d=r.restore(snapshot);q0=r.Bplus@d.qpos[r.qpos_ids]
                z=nonlearned_initial(codec,q0,r.upper-r.lower,seed,index)
            initial = (z - mean_array) / scale_array
            np.save(folder/'initial_free.npy',z)
            np.save(folder/'initial_normalized_free.npy',initial)
            row['initial_hash']=hashlib.sha256(z.tobytes()).hexdigest()
            optimization_start = time.perf_counter()
            if matched:
                step = build_guidance_step(sampling,checked_energy,mean,scale,jac,metric,local_metric,count_query=count_query if v2 else None)
                final,optimization = optimize_matched(initial,step,stages,counts,count_on_completion=not v2)
            else:
                final,optimization=optimize(initial,objective,metric,jac,sampling,limits,progress)
            row['optimization_seconds'] = time.perf_counter() - optimization_start
            atomic_json(folder/'optimization_result.json',optimization)
            row['optimization']= {k:v for k,v in optimization.items() if k!='trace'}
            if optimization['status']!='FINISHED':row['status']=optimization['status']
            else:
                z=mean_array+scale_array*final;candidate=Candidate(codec.decode(z),task.duration,seed)
                np.savez_compressed(folder/'candidate.npz',control=candidate.control,free=z,duration=task.duration,seed=seed)
                row.update(sampled=True,identity=candidate.identity)
                validation_start = time.perf_counter()
                report=validate(candidate,snapshot,task,prop,codec,geometry,profile,**validation_options)
                row['validation_seconds'] = time.perf_counter() - validation_start
                row['validation_elapsed_seconds'] = time.perf_counter() - start
                atomic_json(folder/'validation.json',report)
                row.update(sampled=True,validated=True,status=report['status'],validation=report,identity=candidate.identity)
                if time.perf_counter()-start>budget.max_wall_seconds:raise RuntimeError('BASELINE_WALL_BUDGET_EXHAUSTED_DURING_VALIDATION')
                if report['status']=='PLAN_VALID':
                    score=selection_score(report,task)
                    row['selection_score']=score;valid.append((score,index))
        except (ValueError,RuntimeError,np.linalg.LinAlgError) as error:
            if isinstance(error,ArchitectureViolation):raise
            import traceback
            (folder/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8')
            row.update(status='INCOMPLETE_BUDGET' if 'BUDGET' in str(error) else 'FAILED_NUMERICAL',error=str(error))
        row.update(query_counters=counts,candidate_wall_seconds=time.perf_counter()-candidate_start,cumulative_wall_seconds=time.perf_counter()-start)
        if v2:
            row['total_physical_counts'] = observed_totals(combined_budget, dict(energy_evaluations=counts['attempted_energy_evaluations'],
                gradient_evaluations=counts['full_energy_gradients'], local_metric_refreshes=counts['local_metric_refreshes']))
        records.append(row);atomic_json(folder/'candidate.json',row)
        atomic_json(output/'progress.json',dict(completed=len(records),requested=len(budget.seeds),valid=len(valid)))
    valid.sort();result=dict(status='PLAN_VALID' if valid else 'NO_VALID_CANDIDATE',method=method,comparison_only=True,requested_candidates=len(budget.seeds),
        records=records,sampled=sum(row['sampled'] for row in records),valid=len(valid),selected_index=valid[0][1] if valid else None,
        wall_seconds=time.perf_counter()-start,learning_benefit_status='NOT_RUN')
    if measure_quality:
        from ..v2.ranking import rank
        result.update(rank(records, task, split_clearance=split_clearance))
    atomic_json(output/'planning_result.json',result)
    return dict(passed=bool(valid),**result)
