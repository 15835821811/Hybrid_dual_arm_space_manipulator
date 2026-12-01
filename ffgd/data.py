"""Forward prior data, independent native checks and complete attempt ledger."""
import hashlib
import json
import os
import time
from collections import Counter
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
import mujoco
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from .robot import Robot
from .physics import DifferentiableTree
from .propagation import Propagator, TargetMotion
from .forcing import target_translation
from .geometry import Geometry
from .trajectory import Boundary,BoundaryCodec,basis,derivative_control_operator,knots
from .contracts import ForcePulse,PoseConstraint,PoseInterval,TaskSpec,Candidate
from .conditioning import CONDITION_SCHEMA, JOINT_ENDPOINT_SCHEMA, TASK_CONDITION_SCHEMA, encode_condition
from .orchestration import atomic_json,check_budget
from .validation import validate


def sample_initial_position(robot,config,group,rng):
    """Public mechanical-domain sampling; no DEV task or target is consulted."""
    q=robot.spec.planner_zero+rng.uniform(-config['initial_variation'],config['initial_variation'],17)
    policy=config.get('initial_policy','home_box')
    if policy=='home_box':return q
    if policy!='factorized_limits':raise ValueError('UNKNOWN_INITIAL_PRIOR_POLICY')
    fraction=float(config['initial_limit_fraction']);bins=int(config['initial_strata'])
    if not 0<fraction<1 or bins<2:raise ValueError('INVALID_INITIAL_DOMAIN')
    # Each group sweeps a different coordinate. The next cycle sweeps the next
    # range stratum, including both signs for every coordinate, independent of
    # rejection and family split. Rejected initial states are never resampled.
    j=group%17;stratum=(group//17)%bins
    u=(stratum+rng.uniform())/bins
    midpoint=(robot.lower[j]+robot.upper[j])/2
    halfwidth=(robot.upper[j]-robot.lower[j])*fraction/2
    q[j]=midpoint+(2*u-1)*halfwidth
    return q


def merge_prior(path,config):
    """Concatenate validated prior batches without changing physical examples.

    Family ids are namespaced, never resplit. Parent ledgers retain every failed
    attempt, including ancestors of coordinate-only dataset transformations.
    """
    sources=config['source_datasets']
    if len(sources)<2 or len(set(map(str,sources)))!=len(sources):raise ValueError('DISTINCT_PRIOR_SOURCES_REQUIRED')
    parents=[];batches=[];next_group=0;max_tokens=0;reference=None
    keys=('model_hash','state_mask','control_points','free_dim','geometry_policy_hash','boundary_origin','profile',
          'free_coordinate_schema','terminal_policy','parameter_basis','condition_schema')
    for index,directory in enumerate(sources):
        check_budget();directory=Path(directory)
        manifest=json.loads((directory/'dataset_manifest.json').read_text(encoding='utf-8'))
        data_hash=hashlib.sha256((directory/'prior.npz').read_bytes()).hexdigest()
        if data_hash!=manifest['data_hash'] or manifest['source_kind']!='FF_MODEL_PRIOR':raise ValueError('SOURCE_DATASET_IDENTITY_MISMATCH')
        defaults={'boundary_origin':'pivot_zero','free_coordinate_schema':'physical_position_v1','terminal_policy':'zero_derivatives',
                  'parameter_basis':'control','condition_schema':CONDITION_SCHEMA}
        contract={k:manifest.get(k,defaults.get(k)) for k in keys}
        if any(v is None for v in contract.values()):raise ValueError('INCOMPLETE_PRIOR_CONTRACT')
        if reference is None:reference=contract
        if contract!=reference:raise ValueError('PRIOR_MERGE_CONTRACT_MISMATCH')
        if any(p['data_hash']==data_hash for p in parents):raise ValueError('DUPLICATE_PRIOR_DATA')
        with np.load(directory/'prior.npz') as source:arrays={k:source[k] for k in source.files}
        if 'source_dataset_index' in arrays:raise ValueError('NESTED_MERGE_REQUIRES_FLAT_SOURCE_LIST')
        if len(arrays['z'])!=manifest['accepted']:raise ValueError('SOURCE_COUNT_MISMATCH')
        train=arrays['is_train']
        if set(arrays['group'][train]) & set(arrays['group'][~train]):raise ValueError('FAMILY_SPLIT_LEAK')
        original_groups=arrays['group'].copy()
        unique,inverse=np.unique(original_groups,return_inverse=True)
        arrays['group']=inverse+next_group;next_group+=len(unique)
        arrays['source_dataset_index']=np.full(len(train),index,dtype=np.int64)
        arrays['source_group']=original_groups
        max_tokens=max(max_tokens,arrays['tokens'].shape[1]);batches.append(arrays)
        parents.append(dict(dataset=str(directory.resolve()),data_hash=data_hash,
            manifest_hash=hashlib.sha256((directory/'dataset_manifest.json').read_bytes()).hexdigest(),
            attempts=manifest['attempts'],accepted=manifest['accepted'],
            attempt_directory=manifest.get('parent_attempt_directory',str((directory/'attempts').resolve())),
            motion_patterns=manifest.get('config',{}).get('motion_patterns',[]),
            reason_counts=manifest.get('reason_counts',{})))
    for arrays in batches:
        extra=max_tokens-arrays['tokens'].shape[1]
        arrays['tokens']=np.pad(arrays['tokens'],((0,0),(0,extra),(0,0)))
        arrays['padding']=np.pad(arrays['padding'],((0,0),(0,extra)),constant_values=True)
    if any(set(a)!=set(batches[0]) for a in batches):raise ValueError('PRIOR_ARRAY_SCHEMA_MISMATCH')
    merged={k:np.concatenate([a[k] for a in batches]) for k in batches[0]}
    # Equality is checked again against files, including all unpadded conditions.
    start=0
    for parent in parents:
        with np.load(Path(parent['dataset'])/'prior.npz') as source:
            stop=start+len(source['z'])
            for key in source.files:
                actual=merged['source_group' if key=='group' else key][start:stop]
                if key in ('tokens','padding'):actual=actual[:,:source[key].shape[1]]
                np.testing.assert_array_equal(actual,source[key])
            start=stop
    np.savez_compressed(path/'prior.npz',**merged)
    from collections import Counter
    reasons=Counter()
    for parent in parents:reasons.update(parent['reason_counts'])
    manifest=dict(schema='ffgd_prior_union_v1',source_kind='FF_MODEL_PRIOR',**reference,
        attempts=sum(p['attempts'] for p in parents),accepted=len(merged['z']),
        train=int(merged['is_train'].sum()),val=int((~merged['is_train']).sum()),
        data_hash=hashlib.sha256((path/'prior.npz').read_bytes()).hexdigest(),dataset_path=str(path),
        parents=parents,reason_counts=dict(reasons),transformation_config=config,
        new_physical_trajectories=0,execution_verified=False,
        physical_validation='Inherited native results from byte-identical source examples; family split unchanged')
    atomic_json(path/'dataset_manifest.json',manifest)
    return dict(passed=True,**manifest)


def reencode_duration_coordinates(path,config):
    """Invertible label-unit change on existing validated physical paths only."""
    torch.set_num_threads(1)
    source=Path(config['source_dataset'])
    parent=json.loads((source/'dataset_manifest.json').read_text(encoding='utf-8'))
    parent_hash=hashlib.sha256((source/'prior.npz').read_bytes()).hexdigest()
    if parent_hash!=parent['data_hash'] or parent['source_kind']!='FF_MODEL_PRIOR':raise ValueError('SOURCE_DATASET_IDENTITY_MISMATCH')
    if parent.get('free_coordinate_schema','physical_position_v1')!='physical_position_v1':raise ValueError('SOURCE_FREE_COORDINATES_NOT_PHYSICAL')
    if parent.get('boundary_origin')!='initial_position':raise ValueError('DURATION_REENCODING_REQUIRES_INITIAL_ORIGIN')
    with np.load(source/'prior.npz') as stored:arrays={k:stored[k] for k in stored.files}
    preserved={k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in arrays.items() if k!='z'}
    duration=arrays['duration'];old=arrays['z'];controls=arrays['control'];n=controls.shape[1]
    if not np.all(np.isfinite(duration)&(duration>0)):raise ValueError('INVALID_DATASET_DURATION')
    # Current forward-prior domain fixes zero endpoint derivatives. Reject a
    # different template rather than silently changing its boundary offset.
    if not np.allclose(controls[:,:3],controls[:,0:1],atol=1e-10,rtol=0) or not np.allclose(controls[:,-3:],controls[:,-1:],atol=1e-10,rtol=0):
        raise ValueError('DURATION_REENCODING_BOUNDARY_TEMPLATE_MISMATCH')
    labels=old/duration[:,None]**2;maximum=0.;source_error=0.
    for T in np.unique(duration):
        check_budget();ids=duration==T
        bc=[Boundary(0,k,tuple(range(17)),(0.,)*17) for k in (0,1,2)]
        bc += [Boundary(float(T),k,tuple(range(17)),(0.,)*17) for k in (1,2)]
        codec=BoundaryCodec(n,17,float(T),bc,origin='initial_position')
        if codec.free_dim!=old.shape[1]:raise ValueError('DURATION_REENCODING_FREE_SPACE_MISMATCH')
        baseline=(old[ids]@codec.N.T).reshape(-1,n,17)+controls[ids,0:1]
        decoded=((labels[ids]*T*T)@codec.N.T).reshape(-1,n,17)+controls[ids,0:1]
        source_error=max(source_error,float(np.max(abs(baseline-controls[ids]))))
        maximum=max(maximum,float(np.max(abs(decoded-controls[ids]))))
    if max(maximum,source_error)>1e-10:raise ValueError('DURATION_REENCODING_PHYSICAL_PATH_MISMATCH')
    arrays['z']=labels
    for k,h in preserved.items():
        if hashlib.sha256(np.ascontiguousarray(arrays[k]).tobytes()).hexdigest()!=h:raise ValueError('PHYSICAL_DATA_OR_SPLIT_CHANGED')
    np.savez_compressed(path/'prior.npz',**arrays)
    manifest=dict(parent,schema='ffgd_prior_duration_coordinates_v1',free_coordinate_schema='duration_squared_v1',
        data_hash=hashlib.sha256((path/'prior.npz').read_bytes()).hexdigest(),dataset_path=str(path),
        parent_dataset=str(source.resolve()),parent_data_hash=parent_hash,
        parent_manifest_hash=hashlib.sha256((source/'dataset_manifest.json').read_bytes()).hexdigest(),
        transformation_config=config,unchanged_array_hashes=preserved,maximum_decode_error=maximum,
        original_decode_error=source_error,new_physical_trajectories=0,
        physical_validation='Inherited parent native validation; all physical arrays and splits unchanged, only free-label units transformed')
    atomic_json(path/'dataset_manifest.json',manifest)
    return dict(passed=True,**manifest)


def reencode_free_terminal(path,config):
    """Reuse valid zero-start physical paths in the larger initial-only space.

    This changes labels and removes endpoint derivative constraints; it does
    not manufacture moving endpoints. New free-end examples are separate data.
    """
    torch.set_num_threads(1);source=Path(config['source_dataset'])
    parent=json.loads((source/'dataset_manifest.json').read_text())
    digest=hashlib.sha256((source/'prior.npz').read_bytes()).hexdigest()
    if digest!=parent['data_hash'] or parent['source_kind']!='FF_MODEL_PRIOR':raise ValueError('SOURCE_DATASET_IDENTITY_MISMATCH')
    with np.load(source/'prior.npz') as saved:arrays={k:saved[k] for k in saved.files}
    C=arrays['control'];T=arrays['duration'];n=C.shape[1]
    if C.shape[2]!=17 or not np.allclose(C[:,:3],C[:,0:1],atol=1e-10,rtol=0):raise ValueError('FREE_REENCODING_REQUIRES_ZERO_INITIAL_DERIVATIVES')
    if not np.all(np.isfinite(T)&(T>0)):raise ValueError('INVALID_DURATION')
    bc=[Boundary(0,k,tuple(range(17)),(0.,)*17) for k in (0,1,2)]
    codec=BoundaryCodec(n,17,1.,bc,origin='initial_position')
    physical=(C-C[:,0:1]).reshape(len(C),-1)@codec.N
    decoded=(physical@codec.N.T).reshape(C.shape)+C[:,0:1]
    error=float(np.max(abs(decoded-C)))
    if error>1e-10:raise ValueError('FREE_REENCODING_CHANGED_PHYSICAL_PATH')
    kept={k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in arrays.items() if k!='z'}
    arrays['z']=physical/T[:,None]**2
    np.savez_compressed(path/'prior.npz',**arrays)
    manifest=dict(parent,schema='ffgd_prior_free_terminal_reencoding_v1',terminal_policy='free',free_dim=codec.free_dim,
        boundary_origin='initial_position',free_coordinate_schema='duration_squared_v1',
        parent_dataset=str(source.resolve()),parent_data_hash=digest,
        parent_attempt_directory=parent.get('parent_attempt_directory',str((source/'attempts').resolve())),
        dataset_path=str(path),data_hash=hashlib.sha256((path/'prior.npz').read_bytes()).hexdigest(),
        maximum_decode_error=error,unchanged_array_hashes=kept,new_physical_trajectories=0,
        physical_validation='Parent native validation inherited on identical physical arrays. No moving endpoint/initial velocity evidence is claimed by relabeling.')
    atomic_json(path/'dataset_manifest.json',manifest)
    return dict(passed=True,**manifest)


def reencode_origin(path,config):
    """Relabel immutable model-prior paths in an invertible affine coordinate system.

    No new trajectories or labels derived from evaluation tasks. Physical input
    arrays and TRAIN/VAL membership remain bit-identical; old rejected attempts
    remain available through the explicit parent dependency.
    """
    from .contracts import Snapshot
    torch.set_num_threads(1)
    source=Path(config['source_dataset']);origin=config['boundary_origin']
    if origin!='initial_position':raise ValueError('UNSUPPORTED_REENCODING_ORIGIN')
    parent=json.loads((source/'dataset_manifest.json').read_text(encoding='utf-8'))
    parent_hash=hashlib.sha256((source/'prior.npz').read_bytes()).hexdigest()
    if parent_hash!=parent['data_hash'] or parent['source_kind']!='FF_MODEL_PRIOR':raise ValueError('SOURCE_DATASET_IDENTITY_MISMATCH')
    if parent.get('boundary_origin','pivot_zero')!='pivot_zero':raise ValueError('SOURCE_ORIGIN_NOT_SUPPORTED')
    if parent.get('free_coordinate_schema','physical_position_v1')!='physical_position_v1':raise ValueError('SOURCE_FREE_COORDINATES_NOT_PHYSICAL')
    with np.load(source/'prior.npz') as z:arrays={k:z[k] for k in z.files}
    r=Robot()
    if r.model_hash!=parent['model_hash']:raise ValueError('REENCODING_MODEL_MISMATCH')
    labels=[];cache={};maximum=0.
    preserved={k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in arrays.items() if k!='z'}
    for i,(C,T,state) in enumerate(zip(arrays['control'],arrays['duration'],arrays['initial_state'])):
        if i%16==0:check_budget()
        d=r.restore(Snapshot(r.model_hash,parent['state_mask'],state))
        if np.any(abs(d.qvel)>1e-12):raise ValueError('REENCODING_NONZERO_BOUNDARY_TEMPLATE_NOT_IMPLEMENTED')
        q=r.Bplus@d.qpos[r.qpos_ids];key=(float(T),q.tobytes())
        if key not in cache:
            if len(cache)>8:cache.clear()
            bc=[Boundary(0,j,tuple(range(17)),tuple(q) if j==0 else (0.,)*17) for j in (0,1,2)]+[Boundary(T,j,tuple(range(17)),(0.,)*17) for j in (1,2)]
            cache[key]=(BoundaryCodec(len(C),17,T,bc),BoundaryCodec(len(C),17,T,bc,origin=origin))
        old,new=cache[key]
        np.testing.assert_allclose(old.decode(arrays['z'][i]),C,atol=1e-10,rtol=0)
        np.testing.assert_array_equal(old.N,new.N)
        label=new.encode(C);maximum=max(maximum,float(np.max(abs(new.decode(label)-C))));labels.append(label)
        if (i+1)%200==0:print(json.dumps(dict(reencoded=i+1,total=len(arrays['z']),maximum_decode_error=maximum)),flush=True)
    arrays['z']=np.stack(labels)
    for k,h in preserved.items():
        if hashlib.sha256(np.ascontiguousarray(arrays[k]).tobytes()).hexdigest()!=h:raise ValueError('PHYSICAL_DATA_OR_SPLIT_CHANGED')
    if maximum>1e-10:raise ValueError('REENCODING_PHYSICAL_PATH_MISMATCH')
    train=arrays['z'][arrays['is_train']];std=train.std(0)
    normalized=(train-train.mean(0))/np.maximum(std,1e-8)
    singular=np.linalg.svd(normalized,compute_uv=False)
    diagnostics=dict(empirical_train_rank=int(np.linalg.matrix_rank(normalized)),free_dim=arrays['z'].shape[1],
        train_std_min=float(std.min()),train_std_max=float(std.max()),
        train_correlation_condition=float((singular[0]/singular[-1])**2),
        standardized_constant_initial_reference_norm=float(np.linalg.norm(train.mean(0)/np.maximum(std,1e-8))))
    np.savez_compressed(path/'prior.npz',**arrays)
    manifest=dict(parent,schema='ffgd_prior_affine_origin_v2',boundary_origin=origin,
        data_hash=hashlib.sha256((path/'prior.npz').read_bytes()).hexdigest(),dataset_path=str(path),
        parent_dataset=str(source.resolve()),parent_data_hash=parent_hash,
        parent_manifest_hash=hashlib.sha256((source/'dataset_manifest.json').read_bytes()).hexdigest(),
        parent_attempt_directory=str((source/'attempts').resolve()),transformation_config=config,
        unchanged_array_hashes=preserved,maximum_decode_error=maximum,new_physical_trajectories=0,
        label_diagnostics=diagnostics,
        physical_validation='Inherited parent native results on bit-identical control/initial/time arrays; no new physical validation claimed')
    atomic_json(path/'dataset_manifest.json',manifest)
    return dict(passed=diagnostics['empirical_train_rank']==diagnostics['free_dim'],**manifest)


def sampled_tracking_target(robot,data,requests,start,end,rng):
    """Label a short interval with a free target fitting its endpoint motion."""
    center=(start+end)/2
    first,middle,last=requests
    motion=TargetMotion(robot,data)
    rotation=Rotation.from_quat(motion.initial_pose[[4,5,6,3]])
    world_spin=Rotation.from_matrix(last.rotation@first.rotation.T).as_rotvec()/(end-start)
    data.qvel[motion.dof_ids[3:]]=rotation.inv().apply(world_spin)
    pulses=()
    if rng.random()<.4:
        pulses=(ForcePulse(.25*start,.75*start,rng.normal(0,.006,3)),)
    offsets,_=target_translation(robot,pulses,[start,center,end])
    relative_rotations=Rotation.from_rotvec((np.array([start,end])-center)[:,None]*world_spin).as_matrix()
    delta_rotation=relative_rotations[1]-relative_rotations[0]
    delta_position=last.position-first.position-(offsets[2]-offsets[0])
    center_offset=middle.position-motion.initial_pose[:3]-offsets[1]
    coefficient=(end-start)*np.eye(3)-center*delta_rotation
    data.qvel[motion.dof_ids[:3]]=np.linalg.solve(coefficient,delta_position-delta_rotation@center_offset)
    target,_=TargetMotion(robot,data,pulses).sample(center)
    R=Rotation.from_quat(target[[4,5,6,3]]).as_matrix()
    local_position=R.T@(middle.position-target[:3])
    local_rotation=R.T@middle.rotation
    return PoseInterval(start,end,middle.tip,local_position,local_rotation,frame='target'),pulses


def _prior_shape_failure(robot, codec, control):
    if np.any(control < robot.lower) or np.any(control > robot.upper):
        return 'Q17_BOUNDS'
    limited = robot.model.jnt_limited[robot.joints].astype(bool)
    bounds = robot.model.jnt_range[robot.joints][limited]
    driven = (control @ robot.B.T)[:, limited]
    if np.any(driven < bounds[:, 0]) or np.any(driven > bounds[:, 1]):
        return 'Q67_BOUNDS'
    for order, limits, failure in (
        (1, robot.spec.planner_velocity_limits, 'VELOCITY'),
        (2, robot.spec.planner_acceleration_limits, 'ACCELERATION'),
    ):
        derivative = derivative_control_operator(codec.n, codec.duration, order) @ control
        if np.max(np.abs(derivative) / limits) > 1.:
            return failure
    return None


def _prior_arrays(examples, coordinate_schema):
    max_tokens = max(len(sample['tokens']) for sample in examples)
    tokens = np.zeros((len(examples), max_tokens, 32), np.float32)
    padding = np.ones(tokens.shape[:2], bool)
    for index, sample in enumerate(examples):
        count = len(sample['tokens'])
        tokens[index, :count] = sample['tokens']
        padding[index, :count] = False
    arrays = {key: np.stack([sample[key] for sample in examples])
              for key in ('z', 'control', 'initial_state', 'duration', 'group', 'attempt')}
    if coordinate_schema == 'duration_squared_v1':
        arrays['z'] /= arrays['duration'][:, None] ** 2
    return dict(**arrays, tokens=tokens, padding=padding,
                is_train=np.array([sample['split'] == 'TRAIN' for sample in examples]))


def _prior_npz(path, **arrays):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def _quintic_step(u):
    u = np.clip(u, 0., 1.)
    return u**3 * (10. + u * (-15. + 6. * u))


def _multimodal_task(robot, data, tree, codec, control, pattern, rng, max_waypoints):
    """Build the shared public task once, from one independent nominal motion."""
    duration = codec.duration
    requests = [(duration, 0), (duration, 1)]
    if pattern == 'waypoints':
        count = int(rng.integers(1, max_waypoints + 1))
        times = (np.arange(count) + rng.uniform(.2, .8, count)) / count
        requests += [(float((.13 + .74 * t) * duration), int(rng.integers(2))) for t in times]
    interval_times = ()
    tip = int(rng.integers(2))
    if pattern == 'hold':
        interval_times = (float(rng.uniform(.84, .91) * duration), duration)
    elif pattern == 'track':
        center = float(rng.uniform(.45, .55) * duration)
        half_width = float(rng.uniform(.05, .08) * duration)
        interval_times = (center - half_width, center, center + half_width)
    key_times = sorted({t for t, _ in requests}.union(interval_times))
    grid = np.unique(np.r_[np.linspace(0, duration, 97), knots(codec.n) * duration, key_times])
    nominal = Propagator(tree, robot.snapshot(data))
    states, _ = nominal.native_rollout(codec, codec.encode(control), len(grid) - 1, grid)
    scratch = mujoco.MjData(robot.model)
    observed = {}
    for time_value in key_times:
        scratch.qpos[:] = states[np.searchsorted(grid, time_value)]
        mujoco.mj_kinematics(robot.model, scratch)
        for arm, body in enumerate(robot.tips):
            orientation = scratch.xmat[body].reshape(3, 3)
            position = scratch.xpos[body]
            if arm == 0:
                position = position + orientation[:, 0] * .0475
            observed[time_value, arm] = PoseConstraint(time_value, arm, position, orientation)
    intervals, pulses = (), ()
    if pattern == 'hold':
        final = observed[duration, tip]
        intervals = (PoseInterval(interval_times[0], duration, tip, final.position, final.rotation),)
    elif pattern == 'track':
        target, pulses = sampled_tracking_target(robot, data, [observed[t, tip] for t in interval_times],
                                                 interval_times[0], interval_times[-1], rng)
        intervals = (target,)
    task = TaskSpec(duration, tuple(observed[key] for key in requests), intervals,
                    terminal_policy='free', target_force_pulses=pulses)
    return robot.snapshot(data), task


def _multimodal_family(folder, config, group, split, pattern, tree, geometry, profile):
    from .api import boundary_codec

    robot = tree.robot
    rng = np.random.default_rng(np.random.SeedSequence([config['seed'], group, 0]))
    duration = float(rng.choice(config['duration_choices']))
    time_factor = min(1., (duration / config['motion_time_scale']) ** 2)
    q0 = sample_initial_position(robot, config, group, rng)
    v0 = rng.normal(0., config['initial_velocity_std'], 17)
    delta = rng.normal(0., config['motion_scale'] * time_factor, 17)
    if pattern == 'hold':
        delta *= .72
    q_goal = q0 + delta
    data = robot.new_data()
    data.qpos[robot.qpos_ids] = robot.B @ q0
    data.qvel[robot.dof_ids] = robot.B @ v0
    mujoco.mj_forward(robot.model, data)
    mass = robot.mass(data)
    base, driven = robot.base_dofs, robot.dof_ids
    data.qvel[base] = -np.linalg.solve(mass[np.ix_(base, base)], mass[np.ix_(base, driven)] @ data.qvel[driven])
    mujoco.mj_forward(robot.model, data)

    n = config['control_points']
    codec = boundary_codec(robot, robot.snapshot(data), duration, n, origin='initial_position',
                           terminal_policy='free', parameter_basis='cosine')
    phase = np.linspace(0., 1., 101)
    design = basis(n, phase * duration, duration)
    # For hold, freeze all control points whose support crosses into the hold interval.
    active_end = .65 if pattern == 'hold' else 1.
    tail = n - n // 3 if pattern == 'hold' else n - 1
    u = np.minimum(phase / active_end, 1.)
    initial_velocity_shape = u * (1. - u)**3 * (1. + 3. * u)
    course = q0 + (active_end * duration * initial_velocity_shape[:, None]) * v0
    end_shape = _quintic_step(u)[:, None]

    def fit(goal, offset):
        # The clamped cubic's first three controls fix q/v/a. Close the
        # generating curve at its nominal goal, without changing the runtime codec.
        control = codec.offset.reshape(n, 17).copy()
        control[tail:] = goal
        signal = course + end_shape * (goal - q0) + offset
        rhs = signal - design[:, :3] @ control[:3] - design[:, tail:] @ control[tail:]
        control[3:tail] = np.linalg.lstsq(design[:, 3:tail], rhs, rcond=None)[0]
        return control

    nominal = fit(q_goal, 0.)
    attempts = []
    start_failure = _prior_shape_failure(robot, codec, nominal)
    if start_failure:
        _prior_npz(folder / 'nominal_rejected.npz', control=nominal, initial_state=robot.snapshot(data).state,
                   duration=duration)
        return dict(group=group, split=split, pattern=pattern, complete=False,
                    attempts=[dict(mode='nominal', reason=start_failure)], selected=[])

    snapshot, task = _multimodal_task(robot, data, tree, codec, nominal, pattern, rng, config['max_waypoints'])
    propagator = Propagator(tree, snapshot, target_force_pulses=task.target_force_pulses)
    tokens = encode_condition(robot, snapshot, task, propagator.H.numpy(), schema=TASK_CONDITION_SCHEMA)
    # Keep the same public task and snapshot separate from all latent trajectory data.
    problem = dict(schema='ffgd_public_problem_v1', id=f'multimodal_{config["seed"]}_{group:06d}', split=split,
                   initial={'snapshot_file': 'initial_state.npz'}, task=asdict(task))
    for target in (*problem['task']['poses'], *problem['task']['intervals']):
        target['position'] = target['position'].tolist()
        target['rotation'] = target['rotation'].tolist()
    for pulse in problem['task']['target_force_pulses']:
        pulse['peak_force'] = pulse['peak_force'].tolist()
    atomic_json(folder / 'problem.json', problem)
    _prior_npz(folder / 'initial_state.npz', state=snapshot.state, mask=snapshot.mask, model_hash=snapshot.model_hash)

    # Choose one interval between requested events. For a hold or track task,
    # keep the main perturbation out of the task interval.
    event_times = {0., active_end}
    event_times.update(p.time / duration for p in task.poses if p.time < active_end * duration)
    for interval in task.intervals:
        event_times.update(t / duration for t in (interval.start, interval.end) if t < active_end * duration)
    events = sorted(event_times)
    windows = [(left, right) for left, right in zip(events, events[1:])
               if not any(interval.start / duration <= (left + right) / 2 <= interval.end / duration
                          for interval in task.intervals)]
    windows.sort(key=lambda pair: pair[1] - pair[0], reverse=True)
    selected, selected_paths = [], []
    probe = basis(n, np.linspace(.05, .95, 37) * duration, duration)
    modes = ('nominal',) if split == 'TEST' else ('nominal', 'continuum', 'rigid', 'coordinated')
    for mode_index, mode in enumerate(modes):
        count = 1 if mode_index == 0 else config['tries_per_mode']
        for trial in range(count):
            check_budget()
            proposal = nominal
            if mode_index:
                stream = np.random.default_rng(np.random.SeedSequence([config['seed'], group, mode_index, trial]))
                left, right = windows[trial % min(len(windows), 2)]
                peak = stream.uniform(.30, .70) * (right - left) + left
                window_scale = min(1., ((right - left) / .55)**2)
                shape = _quintic_step((phase - left) / (peak - left)) * _quintic_step((right - phase) / (right - peak))
                direction = stream.normal(size=17)
                if mode == 'continuum':
                    direction[10:] = 0.
                elif mode == 'rigid':
                    direction[:10] = 0.
                direction /= np.max(np.abs(direction))
                amplitude = config['midpoint_scale_rad'] * time_factor * window_scale * .78**trial
                goal = q_goal if mode_index < 3 else q_goal + stream.normal(0., config['terminal_jitter_rad'] * .78**trial, 17)
                proposal = fit(goal, shape[:, None] * (amplitude * direction))
            trajectory = probe @ proposal
            separation = min((float(np.max(np.abs(trajectory - other))) for other in selected_paths), default=None)
            reason = _prior_shape_failure(robot, codec, proposal)
            if reason is None and mode_index and separation < config['minimum_mode_separation_rad'] * time_factor * window_scale:
                reason = 'TOO_SIMILAR'
            key = f'attempt_{mode_index:02d}_{trial:02d}'
            record_path = folder / (key + '.json')
            control_path = folder / (key + '.npz')
            proposal_id = group * (1 + 3 * config['tries_per_mode']) + (1 + (mode_index - 1) * config['tries_per_mode'] + trial if mode_index else 0)
            candidate = Candidate(proposal, duration, proposal_id)
            if record_path.exists():
                record = json.loads(record_path.read_text(encoding='utf-8'))
                if record['candidate_hash'] != candidate.identity or record['npz_sha256'] != hashlib.sha256(control_path.read_bytes()).hexdigest():
                    raise ValueError('MULTIMODAL_RESUME_INPUT_MISMATCH')
            else:
                report, position_error, rotation_error = None, None, None
                if reason is None:
                    report = validate(candidate, snapshot, task, propagator, codec, geometry, profile)
                    if report['status'] == 'INCOMPLETE_VALIDATION':
                        reason = report['status']
                    else:
                        interval_errors = report.get('interval_errors', [])
                        position_error = max([row['position_m'] for row in report['task_errors']]
                                             + [row['maximum_position_m'] for row in interval_errors])
                        rotation_error = max([row['rotation_rad'] for row in report['task_errors']]
                                             + [row['maximum_rotation_rad'] for row in interval_errors])
                        physical_failures = set(report['failures']) - {'task', 'task_intervals'}
                        if physical_failures:
                            reason = '+'.join(sorted(physical_failures))
                        elif mode_index == 0 and report['status'] != 'PLAN_VALID':
                            reason = 'NOMINAL_TASK_NOT_VALID'
                        elif (position_error > config['position_envelope_m']
                              or rotation_error > config['rotation_envelope_rad']):
                            reason = 'OUTSIDE_TASK_ENVELOPE'
                _prior_npz(control_path, control=proposal, z=codec.encode(proposal), duration=duration)
                record = dict(mode=mode, trial=trial, attempt=proposal_id, file=control_path.name,
                              candidate_hash=candidate.identity, npz_sha256=hashlib.sha256(control_path.read_bytes()).hexdigest(),
                              reason=reason, separation_rad=separation, position_error_m=position_error,
                              rotation_error_rad=rotation_error, report=report)
                atomic_json(record_path, record)
            attempts.append({key: value for key, value in record.items() if key != 'report'})
            if record['reason'] is None:
                selected.append(dict(attempts[-1], strict=record['report']['status'] == 'PLAN_VALID'))
                selected_paths.append(trajectory)
                break
        else:
            break
    complete = len(selected) == len(modes)
    if complete:
        _prior_npz(folder / 'condition.npz', tokens=tokens, initial_state=snapshot.state)
    return dict(group=group, split=split, pattern=pattern, complete=complete, attempts=attempts, selected=selected,
                duration=duration, problem_sha256=hashlib.sha256((folder / 'problem.json').read_bytes()).hexdigest(),
                initial_state_sha256=hashlib.sha256((folder / 'initial_state.npz').read_bytes()).hexdigest(),
                condition_sha256=hashlib.sha256((folder / 'condition.npz').read_bytes()).hexdigest() if complete else None)


@lru_cache(maxsize=8)
def _joint_pair_fit_basis(n):
    phase = np.linspace(0., 1., 101)
    design = basis(n, phase, 1.)
    return phase, design, np.linalg.pinv(design[:, 3:-3])


def _joint_pair_control(start, goal, n, midpoint=None):
    """Fit a straight joint-space motion or a sextic through a sampled midpoint."""
    phase, design, fit = _joint_pair_fit_basis(n)
    curve = start + _quintic_step(phase)[:, None] * (goal - start)
    if midpoint is not None:
        u, q_mid = midpoint
        base_mid = start + _quintic_step(u) * (goal - start)
        bump = (phase * (1. - phase) / (u * (1. - u))) ** 3
        curve += bump[:, None] * (q_mid - base_mid)
    control = np.empty((n, len(start)))
    control[:3], control[-3:] = start, goal
    control[3:-3] = fit @ (curve - design[:, :3] @ control[:3] - design[:, -3:] @ control[-3:])
    return control


def _screen_joint_pair(robot, geometry, prop, codec, control, grid, clearance_minimum):
    """Analytic joint and derivative hulls plus sampled native geometry and effort."""
    failure = _prior_shape_failure(robot, codec, control)
    if failure:
        return failure, None, None, None
    free = codec.encode(control)
    states, velocities = prop.native_rollout(codec, free, len(grid)-1, grid)
    accelerations = codec.evaluate(free, grid, 2) @ robot.B.T
    scratch = mujoco.MjData(robot.model)
    base, driven = robot.base_dofs, robot.dof_ids
    clearance, torque = float('inf'), 0.
    for state, velocity, joint_acceleration in zip(states, velocities, accelerations):
        scratch.qpos[:], scratch.qvel[:] = state, velocity
        mujoco.mj_forward(robot.model, scratch)
        clearance = min(clearance, geometry.native_scan(scratch)['minimum'])
        if clearance < clearance_minimum:
            return 'COLLISION', None, clearance, torque
        mass = robot.mass(scratch)
        bias = scratch.qfrc_bias - scratch.qfrc_passive
        base_acceleration = -np.linalg.solve(mass[np.ix_(base, base)], mass[np.ix_(base, driven)] @ joint_acceleration + bias[base])
        force = mass[np.ix_(driven, base)] @ base_acceleration + mass[np.ix_(driven, driven)] @ joint_acceleration + bias[driven]
        torque = max(torque, float(np.max(np.abs(force) / robot.spec.torque_limits)))
        if torque > .8:
            return 'ACTUATOR', None, clearance, torque
    return None, scratch, clearance, torque


def _joint_pair_family(folder, config, group, split, pattern, tree, geometry, profile):
    from .api import boundary_codec
    from .temporal import pose_errors

    robot = tree.robot
    rng = np.random.default_rng(np.random.SeedSequence([config['seed'], group, 0]))
    duration = float(rng.choice(config['duration_choices']))
    n = config['control_points']
    initial_span = config['initial_variation']
    low, high = robot.lower + .025, robot.upper - .025
    initial = robot.spec.planner_zero
    q_start = rng.uniform(np.maximum(low, initial - initial_span), np.minimum(high, initial + initial_span))
    excursion = config['goal_excursion_rad'] * rng.uniform(.40, 1.)
    q_goal = rng.uniform(np.maximum(low, q_start - excursion), np.minimum(high, q_start + excursion))
    q_hint = np.clip(q_goal + rng.normal(0., config['goal_hint_std_rad'], q_goal.shape), robot.lower, robot.upper)
    data = robot.new_data()
    data.qpos[robot.qpos_ids] = robot.B @ q_start
    mujoco.mj_forward(robot.model, data)
    snapshot = robot.snapshot(data)
    codec = boundary_codec(robot, snapshot, duration, n, origin='joint_endpoints', nominal_joint_goal=q_hint,
                           parameter_basis=config.get('parameter_basis','control'))
    prop = Propagator(tree, snapshot)
    grid = np.unique(np.r_[np.linspace(0., duration, config['screen_intervals']+1), knots(n)*duration])
    probe = basis(n, np.linspace(0., duration, 41), duration)
    mode_count = 1 if split=='TEST' else config['modes_per_family']
    attempts, selected, paths = [], [], []
    task = None
    for mode in range(mode_count):
        for trial in range(1 if mode==0 else config['tries_per_mode']):
            check_budget()
            stream = np.random.default_rng(np.random.SeedSequence([config['seed'], group, mode, trial]))
            midpoint = None
            if mode:
                u = stream.uniform(.23, .77)
                perturbation = stream.uniform(-config['midpoint_scale_rad'], config['midpoint_scale_rad'], 17)
                midpoint = (u, (q_start + q_goal) / 2 + perturbation)
            control = _joint_pair_control(q_start, q_goal, n, midpoint)
            path = probe @ control
            distance = min((float(np.max(np.abs(path-p))) for p in paths), default=None)
            reason = 'TOO_SIMILAR' if distance is not None and distance < config['minimum_mode_separation_rad'] else None
            clearance, torque, position_error, rotation_error = None, None, None, None
            if reason is None:
                reason, final, clearance, torque = _screen_joint_pair(robot, geometry, prop, codec, control, grid,
                                                                     profile['physical_geometry_clearance_m'])
            attempt = group * (1 + (config['modes_per_family']-1)*config['tries_per_mode']) + (1 + (mode-1)*config['tries_per_mode'] + trial if mode else 0)
            if reason is None and mode==0:
                poses = []
                for tip, body in enumerate(robot.tips):
                    rotation = final.xmat[body].reshape(3,3)
                    position = final.xpos[body] + (rotation[:,0]*.0475 if tip==0 else 0.)
                    poses.append(PoseConstraint(duration, tip, position, rotation,
                                                profile['position_m'], profile['rotation_rad']))
                task = TaskSpec(duration, tuple(poses), nominal_joint_goal=q_hint)
            if reason is None:
                errors = [pose_errors(robot, final, target) for target in task.poses]
                position_error = max(p for p,_ in errors)
                rotation_error = max(r for _,r in errors)
                if split=='TEST':
                    report = validate(Candidate(control, duration, attempt), snapshot, task, prop, codec, geometry, profile)
                    atomic_json(folder / 'witness_validation.json', report)
                    if report['status']!='PLAN_VALID':
                        reason = 'HOLDOUT_WITNESS_' + report['status']
                    else:
                        position_error = max(row['position_m'] for row in report['task_errors'])
                        rotation_error = max(row['rotation_rad'] for row in report['task_errors'])
                elif position_error>config['position_envelope_m'] or rotation_error>config['rotation_envelope_rad']:
                    reason = 'OUTSIDE_TASK_ENVELOPE'
            record = dict(mode=mode, trial=trial, attempt=attempt, reason=reason, separation_rad=distance,
                          midpoint_phase=None if midpoint is None else midpoint[0], minimum_clearance_m=clearance,
                          max_nominal_torque_ratio=torque, position_error_m=position_error, rotation_error_rad=rotation_error)
            attempts.append(record)
            if reason is None:
                mode_path = folder / f'mode_{mode:02d}.npz'
                _prior_npz(mode_path, control=control, z=codec.encode(control), duration=duration)
                selected.append(dict(record, file=mode_path.name, npz_sha256=hashlib.sha256(mode_path.read_bytes()).hexdigest(),
                                     strict=position_error<=profile['position_m'] and rotation_error<=profile['rotation_rad']))
                paths.append(path)
                break
        else:
            break
    family = dict(group=group, split=split, pattern=pattern, duration=duration, complete=len(selected)==mode_count,
                  attempts=attempts, selected=selected, requested_start=q_start.tolist(), shared_terminal=q_goal.tolist())
    if not family['complete']:
        return family
    poses = [dict(asdict(p), position=p.position.tolist(), rotation=p.rotation.tolist()) for p in task.poses]
    problem = dict(schema='ffgd_public_problem_v1', id=f'joint_pair_{config["seed"]}_{group:06d}', split=split,
                   initial={'snapshot_file':'initial_state.npz'},
                   task=dict(duration=duration, poses=poses, terminal_policy=task.terminal_policy,
                             nominal_joint_goal=q_hint.tolist()))
    atomic_json(folder / 'problem.json', problem)
    _prior_npz(folder / 'initial_state.npz', state=snapshot.state, mask=snapshot.mask, model_hash=snapshot.model_hash)
    tokens = encode_condition(robot, snapshot, task, prop.H.numpy(), schema=JOINT_ENDPOINT_SCHEMA)
    _prior_npz(folder / 'condition.npz', tokens=tokens, initial_state=snapshot.state)
    for filename, key in (('problem.json','problem_sha256'),('initial_state.npz','initial_state_sha256'),('condition.npz','condition_sha256')):
        family[key] = hashlib.sha256((folder / filename).read_bytes()).hexdigest()
    return family


def generate_multimodal(path, config, resume=None):
    """Publish only complete families. Select splits before proposing any modes."""
    joint_pairs = config.get('operation')=='generate_joint_pairs'
    make_family = _joint_pair_family if joint_pairs else _multimodal_family
    counts = config['families_per_pattern']
    patterns = ('joint_pair',) if joint_pairs else tuple(config['motion_patterns'])
    test_only = set(counts) == {'TEST'}
    if (not test_only and set(counts) != {'TRAIN', 'VAL'}) or not all(type(count) is int and count > 0 for count in counts.values()):
        raise ValueError('INVALID_MULTIMODAL_FAMILY_COUNTS')
    if not joint_pairs and (not patterns or len(set(patterns)) != len(patterns) or set(patterns) - {'terminal', 'waypoints', 'hold', 'track'}):
        raise ValueError('INVALID_MULTIMODAL_PATTERNS')
    scales = ('midpoint_scale_rad', 'minimum_mode_separation_rad', 'position_envelope_m', 'rotation_envelope_rad')
    scales += ('goal_excursion_rad',) if joint_pairs else ('motion_time_scale', 'motion_scale')
    for key in scales:
        if not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f'INVALID_MULTIMODAL_SCALE: {key}')
    nonnegative = ('initial_variation',) + (('goal_hint_std_rad',) if joint_pairs else ('terminal_jitter_rad', 'initial_velocity_std'))
    for key in nonnegative:
        if not np.isfinite(config[key]) or config[key] < 0:
            raise ValueError(f'INVALID_MULTIMODAL_SCALE: {key}')
    if (not config['duration_choices'] or not np.isfinite(config['duration_choices']).all()
            or min(config['duration_choices']) <= 0 or config['control_points'] < 12
            or min(config['max_families'], config['tries_per_mode']) < 1
            or not test_only and config['validation_group_modulus'] < 2):
        raise ValueError('INVALID_MULTIMODAL_BUDGET')
    if joint_pairs and (config['modes_per_family']<2 or config['screen_intervals']<16):
        raise ValueError('INVALID_JOINT_PAIR_BUDGET')
    if not joint_pairs and config['max_waypoints']<1:
        raise ValueError('INVALID_MULTIMODAL_WAYPOINT_BUDGET')

    if resume is not None:
        path = Path(resume)
        if json.loads((path / 'generation_config.json').read_text(encoding='utf-8')) != config:
            raise ValueError('resume configuration mismatch')
    else:
        atomic_json(path / 'generation_config.json', config)
    torch.set_num_threads(1)
    robot = Robot()
    tree, geometry = DifferentiableTree(robot), Geometry(robot)
    profile_path = Path(__file__).resolve().parents[1] / 'configs/ffgd/numerical_profile_v1.json'
    profile = json.loads(profile_path.read_text(encoding='utf-8'))
    quotas = {(pattern, split): count for pattern in patterns for split, count in counts.items()}
    completed = Counter()
    families, examples, reasons = [], [], Counter()
    for group in range(config['max_families']):
        check_budget()
        pattern = patterns[group % len(patterns)]
        split = 'TEST' if test_only else ('VAL' if group // len(patterns) % config['validation_group_modulus'] == 0 else 'TRAIN')
        partition = (pattern, split)
        if completed[partition] >= quotas[partition]:
            continue
        folder = path / 'families' / f'{group:06d}'
        folder.mkdir(parents=True, exist_ok=True)
        saved = folder / 'family.json'
        if saved.exists():
            family = json.loads(saved.read_text(encoding='utf-8'))
        else:
            family = make_family(folder, config, group, split, pattern, tree, geometry, profile)
            atomic_json(saved, family)
        reasons.update(str(record['reason']) for record in family['attempts'])
        families.append(family)
        if family['complete']:
            completed[partition] += 1
            for filename, hash_key in (('problem.json', 'problem_sha256'), ('initial_state.npz', 'initial_state_sha256'),
                                       ('condition.npz', 'condition_sha256')):
                if hashlib.sha256((folder / filename).read_bytes()).hexdigest() != family[hash_key]:
                    raise ValueError(f'MULTIMODAL_FAMILY_INPUT_MISMATCH: {folder / filename}')
            if not test_only:
                with np.load(folder / 'condition.npz') as stored:
                    condition = {key: stored[key] for key in stored.files}
                for mode in family['selected']:
                    mode_path = folder / mode['file']
                    if hashlib.sha256(mode_path.read_bytes()).hexdigest() != mode['npz_sha256']:
                        raise ValueError('MULTIMODAL_MODE_HASH_MISMATCH')
                    with np.load(mode_path) as stored:
                        arrays = {key: stored[key] for key in stored.files}
                    examples.append(dict(**arrays, **condition, group=group, split=split, attempt=mode['attempt']))
        progress = dict(families_attempted=len(families), families_complete=sum(completed.values()),
                        proposal_attempts=sum(reasons.values()), published_trajectories=len(examples))
        atomic_json(path / 'progress.json', progress)
        if len(families) % (25 if joint_pairs and not test_only else 5) == 0 or completed == quotas:
            print(json.dumps(progress), flush=True)
        if completed == quotas:
            break

    selected = [row for family in families if family['complete'] for row in family['selected']]
    manifest = dict(schema='ffgd_joint_pair_prior_v1' if joint_pairs else 'ffgd_multimodal_prior_v1',
                    source_kind='HELD_OUT_TASKS' if test_only else 'FF_MODEL_PRIOR',
                    passed=completed == quotas, attempts=sum(reasons.values()), accepted=len(examples),
                    families_attempted=len(families), families_complete=sum(completed.values()),
                    family_coverage={pattern: {split: completed[pattern, split] for split in counts} for pattern in patterns},
                    position_error_max_m=max((row['position_error_m'] for row in selected), default=None),
                    rotation_error_max_rad=max((row['rotation_error_rad'] for row in selected), default=None),
                    reason_counts=dict(reasons), model_hash=robot.model_hash, geometry_policy_hash=geometry.policy_hash,
                    profile=profile, config=config, dataset_path=str(path), execution_verified=False,
                    boundary_origin='joint_endpoints' if joint_pairs else 'initial_position',
                    terminal_policy='zero_derivatives' if joint_pairs else 'free',
                    parameter_basis=config.get('parameter_basis','control') if joint_pairs else 'cosine',
                    free_coordinate_schema='physical_position_v1', condition_schema=JOINT_ENDPOINT_SCHEMA if joint_pairs else TASK_CONDITION_SCHEMA,
                    control_points=config['control_points'], state_mask=robot.snapshot(robot.new_data()).mask,
                    validation_scope='Native physical gates and recorded position/orientation envelopes; no continuous-time collision proof')
    if joint_pairs and not test_only:
        manifest.update(validation_scope='Analytic joint/derivative hulls, native grid geometry and nominal torque. Independent dense validation is required for planning.',
                        sampled_modes_within_task_tolerances=sum(row['strict'] for row in selected),
                        approximate_modes=sum(not row['strict'] for row in selected))
    else:
        manifest.update(strict_modes=sum(row['strict'] for row in selected), approximate_modes=sum(not row['strict'] for row in selected))
    if test_only:
        manifest['problems'] = [dict(pattern=family['pattern'], path=f'families/{family["group"]:06d}/problem.json',
                                     sha256=family['problem_sha256'], initial_state_sha256=family['initial_state_sha256'])
                                for family in families if family['complete']]
        atomic_json(path / 'holdout_manifest.json', manifest)
    elif examples:
        arrays = _prior_arrays(examples, 'physical_position_v1')
        _prior_npz(path / 'prior.npz', **arrays)
        manifest.update(data_hash=hashlib.sha256((path / 'prior.npz').read_bytes()).hexdigest(),
                        train=int(arrays['is_train'].sum()), val=int((~arrays['is_train']).sum()), free_dim=arrays['z'].shape[1])
        atomic_json(path / 'dataset_manifest.json', manifest)
    return manifest


def generate(path,config,resume=None):
    terminal_policy=config.get('terminal_policy','zero_derivatives')
    velocity_std=float(config.get('initial_velocity_std',0.))
    excursion_std=float(config.get('waypoint_excursion_std',0.))
    coordinate_schema=config.get('free_coordinate_schema','physical_position_v1')
    parameter_basis=config.get('parameter_basis','control')
    condition_schema=config.get('condition_schema',CONDITION_SCHEMA)
    patterns=tuple(config.get('motion_patterns',()))
    if set(patterns)-{'waypoints','reaction','hold','track'}:raise ValueError('UNKNOWN_PRIOR_MOTION_PATTERN')
    if terminal_policy not in ('zero_derivatives','free') or not np.isfinite(velocity_std) or velocity_std<0:raise ValueError('INVALID_PRIOR_BOUNDARY_DOMAIN')
    if not np.isfinite(excursion_std) or excursion_std<0:raise ValueError('INVALID_WAYPOINT_EXCURSION_SCALE')
    if coordinate_schema not in ('physical_position_v1','duration_squared_v1'):raise ValueError('INVALID_PRIOR_COORDINATES')
    if resume is not None:
        path=Path(resume)
        if json.loads((path/'generation_config.json').read_text(encoding='utf-8'))!=config:raise ValueError('resume configuration mismatch')
    else:atomic_json(path/'generation_config.json',config)
    (path/'attempts').mkdir(exist_ok=True)
    torch.set_num_threads(1);r=Robot();m=r.model;tree=DifferentiableTree(r);geometry=Geometry(r)
    profile=json.loads((Path(__file__).resolve().parents[1]/'configs/ffgd/numerical_profile_v1.json').read_text())
    n=config['control_points'];accepted=[];attempts=[];cache={}
    started=time.perf_counter()
    for attempt in range(config['max_attempts']):
        check_budget();group=attempt//config['group_size'];split='VAL' if group%config['validation_group_modulus']==0 else 'TRAIN'
        result_path=path/'attempts'/f'{attempt:06d}.json';array_path=result_path.with_suffix('.npz')
        if result_path.exists():
            record=json.loads(result_path.read_text(encoding='utf-8'));attempts.append(record)
            if record['accepted']:
                with np.load(array_path) as saved:accepted.append({**{k:saved[k] for k in saved.files},'split':split,'group':group,'attempt':attempt})
            if len(accepted)>=config['valid_target']:break
            continue
        # Attempt-local streams give exact resumption without a half-written RNG checkpoint.
        rng=np.random.default_rng(np.random.SeedSequence([config['seed'],attempt,1]))
        family_rng=np.random.default_rng(np.random.SeedSequence([config['seed'],group,2]))
        q0=sample_initial_position(r,config,group,family_rng)
        T=float(rng.choice(config['duration_choices']));d=r.new_data();d.qpos[r.qpos_ids]=r.B@q0
        pattern=patterns[group%len(patterns)] if patterns else 'legacy'
        v0=np.zeros(17)
        if velocity_std:
            # General momentum-compatible initial states, independent of DEV
            # goals or future trajectories. All proposed states remain in ledger.
            v0=family_rng.normal(0,velocity_std,17);d.qvel[r.dof_ids]=r.B@v0
            mujoco.mj_forward(m,d);M=r.mass(d);b,a=r.base_dofs,r.dof_ids
            d.qvel[b]=-np.linalg.solve(M[np.ix_(b,b)],M[np.ix_(b,a)]@d.qvel[a])
            mujoco.mj_forward(m,d)
        snapshot=r.snapshot(d)
        key=(group,T)
        if key not in cache:
            if len(cache)>4:cache.clear()
            bc=[Boundary(0,j,tuple(range(17)),tuple(q0 if j==0 else v0 if j==1 else np.zeros(17))) for j in (0,1,2)]
            if terminal_policy=='zero_derivatives':bc += [Boundary(T,j,tuple(range(17)),(0.,)*17) for j in (1,2)]
            cache[key]=BoundaryCodec(n,17,T,bc,origin=config.get('boundary_origin','pivot_zero'),parameter_basis=parameter_basis)
        codec=cache[key]
        motion_factor=1.
        if 'motion_time_scale' in config:
            reference_time=float(config['motion_time_scale'])
            if not np.isfinite(reference_time) or reference_time<=0:raise ValueError('INVALID_MOTION_TIME_SCALE')
            motion_factor=min(1.,(T/reference_time)**2)
        phase=np.linspace(0,1,n);delta=rng.normal(0,config['motion_scale']*motion_factor,17)
        if pattern=='reaction':
            # Linearized momentum compensation at the sampled start, used
            # only to diversify the prior before full physical screening.
            mujoco.mj_forward(m,d)
            coupling=r.mass(d)[np.ix_(r.base_dofs,r.dof_ids)]@r.B
            dependent=slice(10,17) if (group//len(patterns))%2 else slice(0,10)
            J=coupling[:,dependent]
            regularizer=.02*np.linalg.norm(J,2)**2*np.eye(len(r.base_dofs))
            delta[dependent]-=J.T@np.linalg.solve(J@J.T+regularizer,coupling@delta)
        C=q0+phase[:,None]*delta
        C+=np.sin(np.pi*phase)[:,None]*rng.normal(0,config['motion_scale']*.4*motion_factor,17)
        C+=rng.normal(0,config['high_frequency_control_std']*motion_factor,C.shape)
        if patterns and pattern!='track':
            frequency=int(rng.integers(1,5))
            C+=np.sin(2*np.pi*frequency*phase)[:,None]*rng.normal(0,.08*config['motion_scale']*motion_factor,17)
        if pattern=='waypoints' and excursion_std:
            harmonics=np.array([1.,2.])
            excursion=np.sin(2*np.pi*phase[:,None]*harmonics)
            amplitudes=rng.normal(0.,excursion_std*motion_factor/harmonics[:,None],(len(harmonics),17))
            C+=excursion@amplitudes
        if pattern=='hold':
            stop=int(rng.integers(n//2,2*n//3+1))
            C[stop:]=C[stop]
        C[:3]=q0
        if terminal_policy=='zero_derivatives':C[-3:]=q0+delta
        if velocity_std or terminal_policy=='free':C=codec.decode(codec.N.T@(C.ravel()-codec.offset))
        z=codec.encode(C);reason=_prior_shape_failure(r,codec,C)
        if patterns:
            extra=tuple((float(t),int(rng.integers(0,2))) for t in np.sort(rng.uniform(.12*T,.94*T,int(rng.integers(1,8)))))
        else:
            extra=tuple((float(t),int(rng.integers(0,2))) for t in rng.choice([.25*T,.5*T,.75*T],size=int(rng.integers(0,4)),replace=False))
        requests=((T,0),(T,1),*extra)
        hold_times=()
        tracking_tip=int(rng.integers(0,2)) if pattern in ('hold','track') else 0
        if pattern=='hold':
            hold_times=(float(rng.uniform(.80,.90)*T),T)
        if pattern=='track':
            center=float(rng.uniform(.42,.68)*T)
            width=float(rng.uniform(.08,.12)*T)
            hold_times=(center-width,center,center+width)
        label_times={t for t,tip in requests}.union(hold_times)
        grid=np.unique(np.r_[np.linspace(0,T,config['intervals']+1),knots(n)*T,list(label_times)])
        poses={};min_clearance=10.;max_torque=0.
        validation_report=None
        if reason is None:
            prop=Propagator(tree,snapshot)
            qdd=codec.evaluate(z,grid,2)
            xs,vs=prop.native_rollout(codec,z,len(grid)-1,grid=grid);scratch=mujoco.MjData(m)
            for i,t in enumerate(grid):
                scratch.qpos[:]=xs[i];scratch.qvel[:]=vs[i];mujoco.mj_forward(m,scratch)
                if pattern!='track':
                    clearance=geometry.native_scan(scratch)['minimum'];min_clearance=min(min_clearance,clearance)
                    if clearance<0:reason='COLLISION';break
                M=r.mass(scratch);h=scratch.qfrc_bias-scratch.qfrc_passive;a,b=r.dof_ids,r.base_dofs;aa=r.B@qdd[i]
                ab=-np.linalg.solve(M[np.ix_(b,b)],M[np.ix_(b,a)]@aa+h[b]);tau=M[np.ix_(a,b)]@ab+M[np.ix_(a,a)]@aa+h[a]
                max_torque=max(max_torque,float(np.max(abs(tau)/r.spec.torque_limits)))
                if max_torque>config['torque_fraction']:reason='ACTUATOR';break
                if t in label_times:
                    for tip,body in enumerate(r.tips):
                        R=scratch.xmat[body].reshape(3,3).copy();pos=scratch.xpos[body].copy()
                        if tip==0:pos+=R@np.array([.0475,0,0])
                        poses[(t,tip)]=PoseConstraint(t,tip,pos,R)
        tokens=np.empty((0,32),np.float32)
        if reason is None:
            intervals=()
            pulses=()
            if pattern=='hold':
                start,end=hold_times
                fixed=poses[(end,tracking_tip)]
                intervals=(PoseInterval(start,end,tracking_tip,fixed.position,fixed.rotation),)
            if pattern=='track':
                start,_,end=hold_times
                interval,pulses=sampled_tracking_target(r,d,[poses[(t,tracking_tip)] for t in hold_times],start,end,rng)
                snapshot=r.snapshot(d)
                prop=Propagator(tree,snapshot,target_force_pulses=pulses)
                intervals=(interval,)
            task=TaskSpec(T,tuple(poses[key] for key in requests),intervals,terminal_policy=terminal_policy,target_force_pulses=pulses)
            tokens=encode_condition(r,snapshot,task,prop.H.numpy(),schema=condition_schema)
            validation_report=validate(Candidate(C,T,attempt),snapshot,task,prop,codec,geometry,profile)
            min_clearance=validation_report.get('minimum_clearance',min_clearance)
            max_torque=validation_report.get('max_nominal_torque_ratio',max_torque)
            if validation_report['status']!='PLAN_VALID':reason=validation_report['status']+':'+','.join(validation_report.get('failures',[]))
        record=dict(attempt=attempt,group=group,split=split,pattern=pattern,accepted=reason is None,reason=reason,minimum_clearance=min_clearance,max_torque_ratio=max_torque,validation=validation_report,
                    attempt_z_coordinates='physical_position_v1',terminal_policy=terminal_policy)
        item=dict(z=z,control=C,initial_state=snapshot.state,tokens=tokens,duration=T)
        # Every proposed trajectory, including rejected inputs, is recoverable.
        with array_path.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,**item)
        os.replace(array_path.with_suffix('.tmp'),array_path)
        record['input_sha256']=hashlib.sha256(array_path.read_bytes()).hexdigest()
        atomic_json(result_path,record);attempts.append(record)
        if reason is None:accepted.append(dict(**item,split=split,group=group,attempt=attempt))
        atomic_json(path/'progress.json',dict(attempts=len(attempts),accepted=len(accepted),last_completed_attempt=attempt,elapsed_seconds=time.perf_counter()-started))
        if attempt%5==0 or len(accepted)==config['valid_target']:print(json.dumps(dict(attempts=len(attempts),accepted=len(accepted),last_reason=reason,elapsed_seconds=time.perf_counter()-started)),flush=True)
        if len(accepted)>=config['valid_target']:break
    if not accepted:return dict(passed=False,attempts=len(attempts),accepted=0,dataset_path=str(path))
    arrays=_prior_arrays(accepted,coordinate_schema)
    np.savez_compressed(path/'prior.npz',**arrays)
    manifest=dict(schema='ffgd_prior_v1',source_kind='FF_MODEL_PRIOR',attempts=len(attempts),accepted=len(accepted),
                  boundary_origin=config.get('boundary_origin','pivot_zero'),
                  terminal_policy=terminal_policy,free_coordinate_schema=coordinate_schema,
                  parameter_basis=parameter_basis,condition_schema=condition_schema,
                  train=int(arrays['is_train'].sum()),val=int((~arrays['is_train']).sum()),model_hash=r.model_hash,config=config,
                  data_hash=hashlib.sha256((path/'prior.npz').read_bytes()).hexdigest(),state_mask=snapshot.mask,
                  execution_verified=False,geometry_policy_hash=geometry.policy_hash,control_points=n,free_dim=int(arrays['z'].shape[1]),
                  dataset_path=str(path),profile=profile,reason_counts={reason:sum(str(x['reason'])==reason for x in attempts) for reason in sorted(set(str(x['reason']) for x in attempts))},
                  limitations='native independently refined model-valid prior; momentum-compatible joint/base velocity starts; not execution-verified or continuous collision proof',
                  initial_velocity_std=velocity_std)
    manifest['family_coverage']={
        pattern:{split:sum(row['accepted'] and row['split']==split and row.get('pattern','legacy')==pattern for row in attempts)
                 for split in ('TRAIN','VAL')}
        for pattern in sorted({row.get('pattern','legacy') for row in attempts})
    }
    manifest['initial_position_coverage']={split:dict(count=int(mask.sum()),
        minimum=arrays['tokens'][mask,0,5:22].min(0).tolist(),
        maximum=arrays['tokens'][mask,0,5:22].max(0).tolist())
        for split,mask in [('TRAIN',arrays['is_train']),('VAL',~arrays['is_train'])] if mask.any()}
    atomic_json(path/'dataset_manifest.json',manifest)
    return dict(passed=len(accepted)==config['valid_target'],**manifest)
