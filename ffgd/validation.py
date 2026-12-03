"""Independent read-only native candidate validation. No repair or solver calls."""
import hashlib
import json
import numpy as np
import mujoco
from scipy.interpolate import BSpline
from .trajectory import knots
from .contracts import array_hash
from .temporal import inspect_intervals, pose_errors
from .orchestration import check_budget


def input_identity(candidate,snapshot,task):
    records=[dict(time=p.time,tip=p.tip,position=p.position.tolist(),rotation=p.rotation.tolist(),
                  position_tolerance=p.position_tolerance,rotation_tolerance=p.rotation_tolerance,
                  position_enabled=p.position_enabled,rotation_enabled=p.rotation_enabled) for p in task.poses]
    for record,pose in zip(records,task.poses):
        if pose.frame!='world':record['frame']=pose.frame
    value=dict(duration=task.duration,poses=records)
    if task.intervals:
        from dataclasses import asdict
        value['intervals']=[dict(asdict(p),position=p.position.tolist(),rotation=p.rotation.tolist()) for p in task.intervals]
    if task.reference_start is not None:value['reference_start']=task.reference_start.tolist()
    if task.nominal_joint_goal is not None:value['nominal_joint_goal']=task.nominal_joint_goal.tolist()
    if task.terminal_policy!='zero_derivatives':value['terminal_policy']=task.terminal_policy
    if getattr(task,'target_force_pulses',()):value['target_force_pulses']=[dict(start=p.start,end=p.end,peak_force=p.peak_force.tolist()) for p in task.target_force_pulses]
    return hashlib.sha256((candidate.identity+snapshot.model_hash+array_hash(snapshot.state)+json.dumps(value,sort_keys=True)).encode()).hexdigest()


def selection_score(report,task):
    """Rank only independently valid candidates using declared active targets."""
    errors=report.get('task_errors',[])
    if report.get('status')!='PLAN_VALID' or len(errors)!=len(task.poses):
        raise ValueError('SELECTION_REQUIRES_COMPLETE_VALID_REPORT')
    normalized=[]
    for error,target in zip(errors,task.poses):
        if error['time']!=target.time or error['tip']!=target.tip:
            raise ValueError('SELECTION_TASK_REPORT_MISMATCH')
        if target.position_enabled:normalized.append(error['position_m']/target.position_tolerance)
        if target.rotation_enabled:normalized.append(error['rotation_rad']/target.rotation_tolerance)
    intervals=report.get('interval_errors',[])
    if len(intervals)!=len(task.intervals):raise ValueError('SELECTION_REQUIRES_COMPLETE_INTERVAL_REPORT')
    for error,target in zip(intervals,task.intervals):
        if not error['passed'] or error['start']!=target.start or error['end']!=target.end or error['tip']!=target.tip or error['frame']!=target.frame:raise ValueError('SELECTION_INTERVAL_REPORT_MISMATCH')
        if target.position_enabled:normalized.append(error['maximum_position_m']/target.position_tolerance)
        if target.rotation_enabled:normalized.append(error['maximum_rotation_rad']/target.rotation_tolerance)
    return max(normalized,default=0.)+report['max_nominal_torque_ratio']


def validate(candidate,snapshot,task,propagator,codec,geometry,profile,max_intervals=None,*,measure_quality=False,split_clearance=False):
    if getattr(propagator,'prediction_mode',None)=='full_state':
        if measure_quality:
            raise ValueError('Native V2 motion quality requires the reduced propagation contract')
        from .full_state_validation import validate_full_state
        return validate_full_state(candidate,snapshot,task,propagator,codec,geometry,profile)
    def pulse_key(pulses):
        return [(p.start,p.end,tuple(p.peak_force)) for p in pulses]
    if pulse_key(task.target_force_pulses)!=pulse_key(getattr(propagator,'target_force_pulses',())):
        raise ValueError('VALIDATION_TARGET_MOTION_MISMATCH')
    before=input_identity(candidate,snapshot,task);r=propagator.robot;m=r.model
    r.verify_identity()
    failures=[];gates={};report=dict(status='INCOMPLETE_VALIDATION',input_hash=before,gates=gates)
    if candidate.duration!=task.duration or codec.duration!=task.duration:raise ValueError('duration identity mismatch')
    z=codec.encode(candidate.control)
    if snapshot.model_hash!=r.model_hash:raise ValueError('snapshot robot identity mismatch')
    if not np.array_equal(r.restore(snapshot).qpos,propagator.qpos.numpy()):raise ValueError('propagator snapshot mismatch')
    gates['initial_boundary']=bool(np.max(abs(codec.evaluate(z,0)-propagator.initial_q))<=1e-10 and np.max(abs(codec.evaluate(z,0,1)-propagator.initial_v))<=1e-10)
    gates['boundary']=bool(np.max(abs(codec.A@candidate.control.ravel()-codec.b))<=1e-10)
    # B-spline convex hull bounds include all time, not just the sampled knots.
    C=candidate.control
    gates['q17']=bool(np.all(C>=r.lower) and np.all(C<=r.upper))
    C67=C@r.B.T;limited=m.jnt_limited[r.joints].astype(bool);limits=m.jnt_range[r.joints][limited]
    gates['q67']=bool(np.all(C67[:,limited]>=limits[:,0]) and np.all(C67[:,limited]<=limits[:,1]))
    spline=BSpline(knots(codec.n),C,3)
    velocity_ratio=float(np.max(abs(spline.derivative(1).c)/candidate.duration/r.spec.planner_velocity_limits))
    acceleration_ratio=float(np.max(abs(spline.derivative(2).c)/candidate.duration**2/r.spec.planner_acceleration_limits))
    gates['velocity']=velocity_ratio<=1
    gates['acceleration']=acceleration_ratio<=1
    report.update(max_reference_velocity_ratio=velocity_ratio,max_reference_acceleration_ratio=acceleration_ratio)
    previous=None;converged=False;last=None;propagation_mass_calls=0
    endpoints=[time for target in task.intervals for time in (target.start,target.end)]
    force_times=[time for pulse in task.target_force_pulses for time in (pulse.start,(pulse.start+pulse.end)/2,pulse.end)]
    grid=np.unique(np.r_[np.linspace(0,candidate.duration,33),knots(codec.n)*candidate.duration,
                         [p.time for p in task.poses],endpoints,force_times])
    if max_intervals is None:
        max_intervals=max(2048,2*len(grid),int(np.ceil(candidate.duration/m.opt.timestep)))
    limit=max_intervals+len(grid)-33
    if len(grid)-1>limit:raise ValueError('INSUFFICIENT_VALIDATION_REFINEMENT_BUDGET')
    intervals=len(grid)-1
    while intervals<=limit:
        check_budget()
        xs,vs=propagator.native_rollout(codec,z,intervals,grid=grid)
        propagation_mass_calls+=2*len(grid)-1
        d=mujoco.MjData(m);positions=[];rotations=[]
        for x in xs:
            d.qpos[:]=x;mujoco.mj_kinematics(m,d);positions.append(d.geom_xpos.copy());rotations.append(d.geom_xmat.reshape(-1,3,3).copy())
        P,R=np.asarray(positions),np.asarray(rotations)
        spatial_steps=np.max(np.linalg.norm(np.diff(P,axis=0),axis=-1)
                             +np.linalg.norm(np.diff(R,axis=0),axis=(-1,-2))*m.geom_rbound,axis=1)
        spatial_step=float(spatial_steps.max())
        error=None
        if previous is not None:
            oldgrid,oldP,oldR=previous;indices=np.searchsorted(grid,oldgrid)
            if not np.allclose(grid[indices],oldgrid,atol=1e-12):raise RuntimeError('refinement lost old grid')
            error=float(np.max(np.linalg.norm(P[indices]-oldP,axis=-1)+np.linalg.norm(R[indices]-oldR,axis=(-1,-2))*m.geom_rbound))
        step_times=np.diff(grid)
        interval_segments=np.zeros(len(step_times),dtype=bool)
        for target in task.intervals:
            interval_segments|=(grid[:-1]>=target.start)&(grid[1:]<=target.end)
        interval_dt=float(step_times[interval_segments].max(initial=0))
        last=(grid,xs,vs)
        evaluated_intervals=intervals
        if error is not None and error<=profile['prop_finite_volume_m'] and spatial_step<=.002 and interval_dt<=.05:
            converged=True;break
        previous=(grid,P,R)
        split=np.ones(len(step_times),dtype=bool) if error is None or error>profile['prop_finite_volume_m'] else (
            (spatial_steps>.002)|(interval_segments&(step_times>.05)))
        grid=np.unique(np.r_[grid,((grid[:-1]+grid[1:])/2)[split]])
        intervals=len(grid)-1
        if intervals==evaluated_intervals:break
    gates['propagation_and_refinement']=converged
    report.update(intervals=evaluated_intervals,next_required_intervals=None if converged else intervals,geometry_step_m=spatial_step,propagation_volume_error_m=error,
                  native_propagation_mass_calls=propagation_mass_calls)
    if task.intervals:report['maximum_interval_grid_step_s']=interval_dt
    if not converged:
        assert before==input_identity(candidate,snapshot,task)
        report['input_unchanged']=True
        r.verify_identity()
        return report
    grid,xs,vs=last;d=mujoco.MjData(m);min_clearance=10.;min_continuum=10.;minimum_geometry_location=None;max_torque=0.;base_residual=0.;task_errors=[];momentum_linear=0.;momentum_angular=0.
    from .propagation import native_subtree_momentum
    accelerations=codec.evaluate(z,grid,2)
    distance_queries=0
    squared_load=[]
    separated={'minimum_self':None,'minimum_external':None}
    scan_options={'include_continuum':True}
    if split_clearance:scan_options['split_clearance']=True
    for i,t in enumerate(grid):
        if i%128==0:check_budget()
        d.qpos[:]=xs[i];d.qvel[:]=vs[i];mujoco.mj_forward(m,d)
        momentum=native_subtree_momentum(r,d,forward=False)-propagator.H.numpy()
        momentum_linear=max(momentum_linear,float(np.linalg.norm(momentum[:3])))
        momentum_angular=max(momentum_angular,float(np.linalg.norm(momentum[3:])))
        scan=geometry.native_scan(d,**scan_options)
        if split_clearance:
            for key, previous in separated.items():
                gap=scan[key]
                if gap is not None:
                    separated[key]=gap if previous is None else min(previous,gap)
        min_continuum=min(min_continuum,scan['continuum_minimum'])
        if scan['minimum']<min_clearance:
            min_clearance=scan['minimum'];minimum_geometry_location=dict(time=float(t),pair=scan['pair'],
                geom_names=[m.geom(g).name for g in scan['pair']] if scan['pair'] is not None else [])
        distance_queries+=scan['queries']
        M=r.mass(d);h=d.qfrc_bias-d.qfrc_passive;a,b=r.dof_ids,r.base_dofs
        aa=r.B@accelerations[i];ab=-np.linalg.solve(M[np.ix_(b,b)],M[np.ix_(b,a)]@aa+h[b])
        tau=M[np.ix_(a,b)]@ab+M[np.ix_(a,a)]@aa+h[a]
        max_torque=max(max_torque,float(np.max(abs(tau)/r.spec.torque_limits)))
        if measure_quality:
            squared_load.append(float(np.mean((tau/r.spec.torque_limits)**2)))
        base_residual=max(base_residual,float(np.max(abs(M[np.ix_(b,b)]@ab+M[np.ix_(b,a)]@aa+h[b]))))
        for target in task.poses:
            if target.time!=t:continue
            pe,re=pose_errors(r,d,target)
            task_errors.append(dict(time=float(t),tip=target.tip,position_m=pe,rotation_rad=re,
                                    passed=(not target.position_enabled or pe<=target.position_tolerance) and (not target.rotation_enabled or re<=target.rotation_tolerance)))
    gates.update(geometry=min_clearance>=profile['physical_geometry_clearance_m'],actuator=max_torque<=.8,
                 unactuated_equation=base_residual<=1e-8,task=all(e['passed'] for e in task_errors) and len(task_errors)==len(task.poses),
                 world_momentum=momentum_linear<=profile['momentum_linear_kg_m_s'] and momentum_angular<=profile['momentum_angular_kg_m2_s'])
    if task.intervals:
        report['interval_errors']=inspect_intervals(r,task,grid,xs)
        gates['task_intervals']=all(row['passed'] for row in report['interval_errors'])
    failures=[k for k,v in gates.items() if not v]
    report.update(status='PLAN_VALID' if not failures else 'REJECTED',failures=failures,minimum_clearance=min_clearance,minimum_continuum_clearance=min_continuum,
                  minimum_geometry_location=minimum_geometry_location,
                  max_nominal_torque_ratio=max_torque,base_residual=base_residual,task_errors=task_errors,
                  continuous_time_collision_proof=False,grid_points=len(grid),output_candidate_hash=candidate.identity)
    report.update(momentum_linear=momentum_linear,momentum_angular=momentum_angular)
    report.update(r.base_excursion(xs[:,r.base_qpos]))
    if measure_quality:
        accel_loss=np.mean((accelerations/r.spec.planner_acceleration_limits)**2,axis=1)
        report['motion_quality']=dict(peak_torque_ratio=max_torque,
            rms_torque_ratio=float(np.sqrt(np.trapz(squared_load,grid)/task.duration)),
            normalized_acceleration_integral=float(np.trapz(accel_loss,grid)/task.duration),
            minimum_clearance_m=min_clearance, maximum_base_translation_m=report['maximum_base_translation_m'],
            maximum_base_rotation_rad=report['maximum_base_rotation_rad'])
        if split_clearance:
            report['motion_quality'].update(minimum_self_clearance_m=separated['minimum_self'],
                                            minimum_external_clearance_m=separated['minimum_external'])
    report.update(native_geometry_distance_queries=distance_queries,native_actuation_mass_calls=len(grid))
    after=input_identity(candidate,snapshot,task)
    if before!=after:raise RuntimeError('VALIDATOR_MUTATED_INPUT')
    report['input_unchanged']=True
    r.verify_identity()
    return report
