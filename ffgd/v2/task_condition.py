"""Versioned public condition tokens and residual coordinates for FFGD V2."""
from dataclasses import dataclass
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

from ..api import task_codec
from ..contracts import PoseConstraint, TaskSpec, immutable
from ..data import _joint_pair_control
from ..model_io import bind_free_coordinates
from ..physics import tensor
from ..propagation import TargetMotion
from ..temporal import world_goal
from .hints import PathEndpoint, _fixed_base, estimate_endpoint, synchronous_hints, terminal_pair
from .history import check_digest, read_json


TASK_CONDITION_V2 = 'world_task_local_base_optional_float_hint_v1'
TASK_CONDITION_HYBRID = 'free_floating_task_hybrid_v2'
TASK_CONDITION_SCHEMAS = (TASK_CONDITION_V2, TASK_CONDITION_HYBRID)
COORDINATE_PARTITION = (306, 17)
CONDITION_MODES = ('hint_only', 'world_only', 'world_and_hint')
HINT_TOKEN = 6
HINT_MASK_COLUMN = 29


@dataclass(frozen=True)
class EndpointHint:
    goal: np.ndarray
    position_error_m: float
    rotation_error_rad: float
    joint_clearance_rad: float

    def __post_init__(self):
        object.__setattr__(self, 'goal', immutable(self.goal))
        quality = (self.position_error_m, self.rotation_error_rad, self.joint_clearance_rad)
        if self.goal.shape != (17,) or not np.isfinite(quality).all() or min(quality) < 0.:
            raise ValueError('Invalid public endpoint hint')

    @classmethod
    def from_estimate(cls, receipt):
        chosen = receipt['chosen']
        margin = chosen['joint_clearance_rad']
        if margin < -1e-9:
            return None
        return cls(chosen['goal'], max(row['position_error_m'] for row in chosen['tips']),
                   max(row['rotation_error_rad'] for row in chosen['tips']), max(0., margin))


def active_hint(hint, mode, mask):
    if mode not in CONDITION_MODES:
        raise ValueError(f'Unknown V2 condition mode: {mode}')
    return hint if mask and mode != 'world_only' else None


def _one_token(kind, values):
    features = np.asarray(values)
    token = np.zeros(32, dtype=np.float32)
    token[kind] = 1.
    token[9:9+len(features)] = features
    return token


def encode_task(robot, snapshot, task, momentum, hint, mode='world_and_hint', *, mask=True):
    """Encode positions/orientations of goals and objects in the initial base frame."""
    hint = active_hint(hint, mode, mask)
    data = robot.restore(snapshot)
    mujoco.mj_kinematics(robot.model, data)
    q0 = robot.Bplus @ data.qpos[robot.qpos_ids]
    v0 = robot.Bplus @ data.qvel[robot.dof_ids]
    base = data.qpos[robot.base_qpos]
    origin = base[:3]
    to_local = data.xmat[robot.base_body].reshape(3, 3).T
    base_velocity = data.qvel[robot.base_dofs]
    momentum = np.asarray(momentum)
    angular_at_base = momentum[3:] - np.cross(origin, momentum[:3])
    free_target = robot.model.joint(robot.spec.target_free_joint_name)
    target = int(robot.model.jnt_bodyid[free_target.id])
    target_dof = int(free_target.dofadr[0])
    target_rotation = data.xmat[target].reshape(3, 3)
    target_velocity = data.qvel[target_dof:target_dof+6]
    quaternion = base[3:] if base[3] >= 0. else -base[3:]
    tokens = [
        _one_token(0, np.r_[q0, task.duration, len(task.poses), len(task.intervals)]),
        _one_token(1, v0),
        _one_token(2, np.r_[origin, quaternion, to_local @ base_velocity[:3], base_velocity[3:],
                           to_local @ momentum[:3], to_local @ angular_at_base]),
        _one_token(5, np.r_[to_local @ (data.xpos[target] - origin), (to_local @ target_rotation)[:, :2].T.ravel(),
                           to_local @ target_velocity[:3], to_local @ target_rotation @ target_velocity[3:]]),
    ]
    if task.reference_start is not None:
        tokens.append(_one_token(8, task.reference_start[2]))
    if mode != 'hint_only':
        relative = any(item.frame == 'target' for item in (*task.poses, *task.intervals))
        future = TargetMotion(robot, data, task.target_force_pulses) if relative else None
        for item in (*task.poses, *task.intervals):
            interval = hasattr(item, 'start')
            start, end = (item.start, item.end) if interval else (item.time, item.time)
            is_target_frame = item.frame == 'target'
            if is_target_frame:
                state, _ = future.sample([start])
                rotation = Rotation.from_quat(state[:, [4, 5, 6, 3]]).as_matrix()
                location, rotation = world_goal(item, state[:, :3], rotation, 0)
            else:
                location, rotation = item.position, item.rotation
            tokens.append(_one_token(3, np.r_[item.tip == 0, item.tip == 1, start/task.duration, end/task.duration,
                                              to_local @ (location-origin), (to_local @ rotation)[:, :2].T.ravel(),
                                              item.position_tolerance, item.rotation_tolerance, item.position_enabled,
                                              item.rotation_enabled, is_target_frame, interval]))
    for box in robot.scene.boxes:
        tokens.append(_one_token(4, np.r_[1., 0., to_local @ (box.center-origin), box.half_size,
                                          (to_local @ box.rotation)[:, :2].T.ravel()]))
    for sphere in robot.scene.spheres:
        tokens.append(_one_token(4, np.r_[0., 1., to_local @ (sphere.center-origin), sphere.radius]))
    for pulse in task.target_force_pulses:
        tokens.append(_one_token(7, np.r_[pulse.start/task.duration, pulse.end/task.duration, to_local @ pulse.peak_force]))
    hint_values = np.zeros(21) if hint is None else np.r_[hint.goal-q0, hint.position_error_m, hint.rotation_error_rad,
                                                         hint.joint_clearance_rad, 1.]
    tokens.append(_one_token(HINT_TOKEN, hint_values))
    result = np.asarray(tokens)
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite public task condition')
    return result


def residual_codec(robot, snapshot, task, hint, mode='world_and_hint', *, mask=True):
    """Use the selected reference as the origin of the unchanged boundary nullspace."""
    hint = active_hint(hint, mode, mask)
    codec = task_codec(robot, snapshot, task, 24, origin='initial_position', parameter_basis='interior_cosine')
    if codec.free_dim != sum(COORDINATE_PARTITION):
        raise ValueError('FFGD V2 requires 306 interior and 17 terminal free coordinates')
    q0 = codec.reference_start[0]
    reference = np.broadcast_to(q0, (codec.n, codec.dof)) if hint is None else _joint_pair_control(q0, hint.goal, codec.n)
    anchor = reference.reshape(-1)
    # At a moving initial state only the known boundary component is lifted.
    # N.T @ (control - anchor) is still the learned residual in all 323 coordinates.
    codec.offset += codec.N @ (codec.N.T @ (anchor - codec.offset))
    return codec


def _terminal_hint_task(robot, snapshot, task):
    try:
        terminal_pair(task)
        return task
    except ValueError:
        if task.terminal_policy != 'zero_derivatives':
            return None
    anchors = {pose.tip:pose for pose in task.poses if pose.time == task.duration}
    for interval in task.intervals:
        if interval.end == task.duration:
            anchors.setdefault(interval.tip, interval)
    if set(anchors) != {0, 1} or any(not p.position_enabled or not p.rotation_enabled for p in anchors.values()):
        return None
    poses = []
    for tip, obligation in sorted(anchors.items()):
        if obligation.frame == 'target':
            target = TargetMotion(robot, robot.restore(snapshot), task.target_force_pulses)
            states, _ = target.sample([task.duration])
            orientation = Rotation.from_quat(states[:, [4,5,6,3]]).as_matrix()
            position, rotation = world_goal(obligation, states[:, :3], orientation, 0)
        else:
            position, rotation = obligation.position, obligation.rotation
        poses.append(PoseConstraint(task.duration, tip, position, rotation,
                                    obligation.position_tolerance, obligation.rotation_tolerance))
    return TaskSpec(task.duration, tuple(poses), reference_start=task.reference_start,
                    target_force_pulses=task.target_force_pulses)


def estimate_task_hint(robot, snapshot, task, policy):
    """Use the same published estimator settings for labels and planning."""
    started = time.perf_counter()
    terminal = _terminal_hint_task(robot, snapshot, task)
    if terminal is None:
        return None
    mode = policy['strategy']
    resolution = policy['default_quantization_rad']
    parameters = policy['estimator_settings']
    if mode == 'H1':
        estimate = synchronous_hints(robot, snapshot, terminal, resolution=resolution, **parameters)
        return dict(estimate, chosen=estimate['h1'])
    if mode != 'H0':
        raise ValueError(f'Unknown public hint strategy {mode}')
    fixed = _fixed_base(robot, snapshot, terminal_pair(terminal), resolution)
    solver = PathEndpoint(robot, snapshot, terminal, parameters['intervals'])
    with torch.no_grad():
        _, _, report = solver.evaluate(tensor(fixed['goal']), 'synchronous', None)
    return dict(schema='ffgd_public_fixed_endpoint_v2', status='H0_USED', fixed=fixed, chosen=report,
                costs=vars(solver.costs), wall_seconds=time.perf_counter()-started)


def cached_public_reference(settings, task_file):
    """Validate an experiment's memoized estimate against the same public inputs."""
    from pathlib import Path

    task_file = Path(task_file)
    reference_file = Path(settings['path'])
    check_digest(reference_file, settings['sha256'])
    reference = read_json(reference_file)
    if reference['schema'] != 'ffgd_shared_public_reference_v2':
        raise ValueError('Unregistered public reference receipt')
    check_digest(task_file, reference['public_problem_sha256'])
    state_file = read_json(task_file)['initial'].get('snapshot_file')
    if state_file is not None:
        check_digest(task_file.parent/state_file, reference['public_initial_sha256'])
    choice = settings['strategy']
    if choice not in ('H0', 'PRIMARY'):
        raise ValueError('Unregistered public reference choice')
    return dict(reference[choice], receipt_sha256=settings['sha256'], policy=reference['policy'], strategy=choice)


def bind_public_prior(robot, snapshot, task, checkpoint, *, use_hint=True, reference_receipt=None):
    """Bind inference to the same public provider, mask and residual units as training."""
    manifest = checkpoint['dataset_manifest']
    schema = manifest.get('condition_schema')
    if schema not in TASK_CONDITION_SCHEMAS:
        raise ValueError('Expected a world-task residual checkpoint')
    mode = checkpoint['v2_condition_mode']
    if schema == TASK_CONDITION_HYBRID:
        policy = manifest['hint_parameters']
        if reference_receipt is None:
            estimate = estimate_task_hint(robot, snapshot, task, policy)
        else:
            if reference_receipt['strategy'] != 'PRIMARY' or reference_receipt['policy'] != policy:
                raise ValueError('Cached estimator differs from the selected training reference contract')
            estimate = reference_receipt['estimate']
        reference = None if estimate is None else EndpointHint.from_estimate(estimate)
        hint = active_hint(reference, mode, use_hint)
        status = ('NO_PUBLIC_REFERENCE_HINT' if reference is None else 'VISIBLE' if hint is not None else 'TOKEN_MASKED')
        report = dict(status=status, hint_mask=hint is not None, condition_mode=mode, endpoint_estimate=estimate,
                      reference_hint_used=reference is not None, shared_residual_reference=True, partition=list(COORDINATE_PARTITION))
        if reference_receipt is not None:
            report.update(reference_receipt_sha256=reference_receipt['receipt_sha256'],
                          equivalent_frontend_seconds=reference_receipt['equivalent_wall_seconds'])
        return residual_codec(robot, snapshot, task, reference), bind_free_coordinates(checkpoint, task.duration), hint, report
    if reference_receipt is not None:
        raise ValueError('A legacy checkpoint requires its original estimator contract')
    estimate = None
    if mode == 'world_only' or not use_hint:
        status = 'MASKED'
    else:
        terminal = _terminal_hint_task(robot, snapshot, task)
        if terminal is None:
            status = 'TASK_WITHOUT_DUAL_TERMINAL_HINT'
        else:
            parameters = checkpoint['dataset_manifest']['hint_parameters']
            estimate = estimate_endpoint(robot, snapshot, terminal, **parameters)
            status = 'ESTIMATED'
    hint = EndpointHint.from_estimate(estimate) if estimate is not None else None
    if hint is None:
        checkpoint = dict(checkpoint, mean=checkpoint['mean_without_hint'], scale=checkpoint['scale_without_hint'])
    checkpoint = bind_free_coordinates(checkpoint, task.duration)
    codec = residual_codec(robot, snapshot, task, hint, mode)
    report = dict(status=status, hint_mask=hint is not None, condition_mode=mode,
                  endpoint_estimate=estimate, partition=list(COORDINATE_PARTITION))
    return codec, checkpoint, hint, report
