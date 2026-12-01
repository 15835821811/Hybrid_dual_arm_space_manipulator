"""Generate different spline motions for the same public two-tip world task."""
import time

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ..api import boundary_codec
from ..contracts import Candidate, PoseConstraint, SceneSpec, TaskSpec
from ..data import _joint_pair_control, _prior_shape_failure, _quintic_step, _screen_joint_pair
from ..geometry import Geometry
from ..guidance_metric import instantaneous_tip_jacobians
from ..physics import DifferentiableTree
from ..propagation import Propagator
from ..robot import Robot
from ..temporal import pose_errors
from ..trajectory import knots
from ..validation import validate
from .family_geometry import ObstaclePlacement, scene_with_obstacle
from .hints import TIP_OFFSET, reference_controls


MODE_TYPES = ('continuum_first', 'rigid_first', 'coordinated_reaction', 'offset_middle', 'offset_two_times')


def slot_spec(index, split, config):
    short = index % 4 >= 2
    tight = bool(index % 2)
    name = 'short' if short else 'standard'
    return dict(index=index, id=f'v2_{split.lower()}_{index:04d}', split=split,
                profile=f'{name}_{"tight" if tight else "roomy"}', tight=tight, detour=bool(index//4 % 2),
                active=short and index//8 % 3 == 0, obstacle='box' if index//8 % 2 else 'sphere',
                durations=config['durations_seconds'][name])


def _random_start(robot, start, rng, active):
    data = robot.new_data()
    data.qpos[robot.qpos_ids] = robot.B @ start
    frame = Rotation.from_rotvec(rng.uniform(-.22, .22, 3))
    shift = rng.uniform(-.16, .16, 3)
    target = robot.model.joint(robot.spec.target_free_joint_name)
    target_qpos = int(target.qposadr[0])
    for start_address in (robot.base_qpos[0], target_qpos):
        x = slice(start_address, start_address+3)
        q = slice(start_address+3, start_address+7)
        data.qpos[x] = shift + frame.apply(data.qpos[x])
        previous = Rotation.from_quat(data.qpos[q][[1, 2, 3, 0]])
        data.qpos[q] = (frame * previous).as_quat()[[3, 0, 1, 2]]
    drift = (0.008, 0.022) if active else (0.003, 0.008)
    data.qvel[robot.base_dofs[:3]] = frame.apply(rng.uniform(-drift[0], drift[0], 3))
    data.qvel[robot.base_dofs[3:]] = rng.uniform(-drift[1], drift[1], 3)
    mujoco.mj_forward(robot.model, data)
    return data


def _world_poses(robot, state, duration, profile):
    output = []
    for tip, body in enumerate(robot.tips):
        rotation = state.xmat[body].reshape(3, 3)
        position = state.xpos[body] + (rotation @ TIP_OFFSET if tip == 0 else 0.)
        output.append(PoseConstraint(duration, tip, position, rotation, profile['position_m'], profile['rotation_rad']))
    return tuple(output)


def _native_paths(prop, codec, control, grid):
    return prop.native_rollout(codec, codec.encode(control), len(grid)-1, grid)


class FamilyFactory:
    """Per-worker immutable model fixtures and independent task seeds."""
    def __init__(self, config, profile, excluded):
        self.config, self.profile, self.excluded = config, profile, np.asarray(excluded)
        self.robot = Robot()
        self.geometry = Geometry(self.robot)
        self.tree = DifferentiableTree(self.robot)
        self.obstacles = {}

    def propose(self, slot, rng):
        robot, config, profile = self.robot, self.config, self.profile
        lower, upper = robot.lower + .025, robot.upper - .025
        start = np.clip(robot.spec.planner_zero + rng.uniform(-.50, .50, 17), lower, upper)
        if len(self.excluded) and np.min(np.max(abs(self.excluded-start), axis=1)) < config['minimum_initial_separation_rad']:
            return None, 'START_NEAR_EXCLUDED_FAMILY'
        excursion = rng.uniform(.70, .99) if slot['active'] else rng.uniform(.28, .72)
        end = rng.uniform(np.maximum(lower, start-excursion), np.minimum(upper, start+excursion))
        if float(np.max(abs(end-start))) < .23:
            return None, 'SMALL_JOINT_EXCURSION'
        dt = float(robot.model.opt.timestep)
        duration = float(round(rng.uniform(*slot['durations'])/dt)*dt)
        initial = _random_start(robot, start, rng, slot['active'])
        snapshot = robot.snapshot(initial)
        codec = boundary_codec(robot, snapshot, duration, 24, origin='initial_position', parameter_basis='interior_cosine')
        prop = Propagator(self.tree, snapshot)
        uniform = np.linspace(0., duration, 75)
        grid = np.unique(np.r_[uniform, knots(24)*duration])
        direct = _joint_pair_control(start, end, 24)
        witness = direct
        if slot['detour']:
            phase = float(rng.uniform(.33, .67))
            center = start + _quintic_step(phase) * (end-start)
            excursion = rng.uniform(.12, .27 if slot['active'] else .23)
            witness = _joint_pair_control(start, end, 24, (phase, center+rng.uniform(-excursion, excursion, 17)))
        bad, terminal, _, _ = _screen_joint_pair(robot, self.geometry, prop, codec, witness, grid, .001)
        if bad is not None:
            return None, 'OPEN_WITNESS_' + bad
        poses = _world_poses(robot, terminal, duration, profile)
        path, _ = _native_paths(prop, codec, witness, grid)
        straight = _native_paths(prop, codec, direct, grid)[0] if slot['detour'] else path
        if slot['detour'] and not slot['tight']:
            terminal.qpos[:] = straight[-1]
            mujoco.mj_kinematics(robot.model, terminal)
            if max(pose_errors(robot, terminal, pose)[0] for pose in poses) <= .005:
                return None, 'STRAIGHT_WORLD_POSE_TOO_CLOSE'
        kind = slot['obstacle']
        if kind not in self.obstacles:
            self.obstacles[kind] = ObstaclePlacement(kind)
        scene = self.obstacles[kind].choose(path, straight, rng, tight=slot['tight'], detour=slot['detour'])
        if scene is None:
            return None, 'NO_SCENE_WITNESS_CLEARANCE'
        environment = scene_with_obstacle(kind, scene['center'])
        if slot.get('second_obstacle', False):
            extra_kind = 'box' if kind == 'sphere' else 'sphere'
            if extra_kind not in self.obstacles:
                self.obstacles[extra_kind] = ObstaclePlacement(extra_kind)
            extra = self.obstacles[extra_kind].choose(path, straight, rng, tight=False, detour=False)
            if extra is None or np.linalg.norm(extra['center']-scene['center']) < .16:
                return None, 'NO_DISTINCT_SECOND_OBSTACLE'
            second = scene_with_obstacle(extra_kind, extra['center'])
            scene['second_obstacle_center_m'] = extra['center'].tolist()
            environment = SceneSpec(environment.boxes+second.boxes, environment.spheres+second.spheres)
        physical = Robot(scene=environment)
        # Adding static bodies changes MuJoCo's integration-state size through
        # the external-wrench array. Build the public state in the scene model.
        admitted = physical.new_data()
        admitted.qpos[:], admitted.qvel[:] = initial.qpos, initial.qvel
        mujoco.mj_forward(physical.model, admitted)
        snapped = physical.snapshot(admitted)
        task = TaskSpec(duration, poses)
        scene_prop = Propagator(DifferentiableTree(physical), snapped)
        geometry = Geometry(physical)
        checked = validate(Candidate(witness, duration, 0), snapped, task, scene_prop, codec, geometry, profile)
        if checked['status'] != 'PLAN_VALID':
            return None, 'ANCHOR_' + '+'.join(checked.get('failures', [checked['status']]))
        dynamic = max(checked['max_reference_velocity_ratio'], checked['max_reference_acceleration_ratio'],
                      checked['max_nominal_torque_ratio'] / .8)
        if slot['active'] and dynamic < config['active_dynamics_ratio']:
            return None, 'DYNAMIC_LIMITS_NOT_ACTIVE'
        if slot['tight']:
            primary_index = int(slot.get('second_obstacle', False) and kind == 'sphere')
            obstacle = physical.model.geom(f'ffgd_obstacle_geom_{primary_index}').id
            location = checked['minimum_geometry_location']
            if not .001 <= checked['minimum_clearance'] <= .009 or obstacle not in location['pair']:
                return None, 'ANCHOR_NOT_TIGHT_AFTER_NATIVE_REFINEMENT'
        return dict(robot=physical, snapshot=snapped, task=task, prop=scene_prop, geometry=geometry,
                    codec=codec, start=start, control=witness, direct_control=direct, scene=scene,
                    report=checked, dynamic_ratio=dynamic), None


class ModeGenerator:
    """Retarget an offline path deformation with native whole-path propagation."""
    def __init__(self, anchor, config, profile):
        self.anchor, self.config, self.profile = anchor, config, profile
        self.robot, self.codec, self.prop, self.task = (anchor[key] for key in ('robot', 'codec', 'prop', 'task'))
        self.grid = np.unique(np.r_[np.linspace(0., self.task.duration, config['coarse_intervals']+1),
                                    knots(self.codec.n)*self.task.duration])
        self.q0, self.qf = anchor['start'], anchor['control'][-1].copy()
        self.scratch = self.robot.restore(anchor['snapshot'])
        _, self.start_map = instantaneous_tip_jacobians(self.robot, self.scratch)
        self.endpoint_lift = _joint_pair_control(np.zeros(17), np.ones(17), self.codec.n)
        self.sync = _joint_pair_control(self.q0, self.qf, self.codec.n)
        self.path_calls = 0
        self.metric_calls = 1
        _, state, _ = self._evaluate(anchor['control'])
        jac = self._jacobian(state)
        _, singular, vectors = np.linalg.svd(jac, full_matrices=True)
        self.tangent = vectors[np.count_nonzero(singular > 1e-8):].T

    def _evaluate(self, control):
        self.path_calls += 1
        qpos, qvel = _native_paths(self.prop, self.codec, control, self.grid)
        data = self.scratch
        data.qpos[:], data.qvel[:] = qpos[-1], qvel[-1]
        mujoco.mj_kinematics(self.robot.model, data)
        residual = []
        for pose in self.task.poses:
            body = self.robot.tips[pose.tip]
            rotation = data.xmat[body].reshape(3, 3)
            position = data.xpos[body] + (rotation @ TIP_OFFSET if pose.tip == 0 else 0.)
            residual.extend((position - pose.position) / pose.position_tolerance)
            residual.extend(Rotation.from_matrix(pose.rotation.T @ rotation).as_rotvec() / pose.rotation_tolerance)
        return np.asarray(residual), qpos[-1], qpos

    def _jacobian(self, state):
        self.metric_calls += 1
        self.scratch.qpos[:] = state
        map_at_end, _ = instantaneous_tip_jacobians(self.robot, self.scratch)
        return np.vstack([np.vstack((jac[:3]/pose.position_tolerance, pose.rotation.T @ jac[3:]/pose.rotation_tolerance))
                          for pose, jac in zip(self.task.poses, map_at_end)])

    def _offset(self, mode, decay, rng):
        if mode == 'coordinated_reaction':
            coupling = self.start_map[self.robot.base_dofs]
            sway = rng.normal(size=17)
            co = sway - coupling.T @ np.linalg.solve(coupling @ coupling.T + 1e-6*np.eye(6), coupling@sway)
            co *= .13 / max(1e-10, np.max(abs(co)))
            trial = reference_controls(self.codec, self.q0, self.qf, mode, co)
        elif mode in MODE_TYPES[:2]:
            trial = reference_controls(self.codec, self.q0, self.qf, mode)
        else:
            phase = float(rng.uniform(.24, .72))
            middle = self.q0 + _quintic_step(phase)*(self.qf-self.q0)
            trial = _joint_pair_control(self.q0, self.qf, 24, (phase, middle+rng.uniform(-.17, .17, 17)))
            if mode == 'offset_two_times':
                phase = .80 if phase < .50 else .20
                middle = self.q0 + _quintic_step(phase)*(self.qf-self.q0)
                trial += _joint_pair_control(self.q0, self.qf, 24, (phase, middle+rng.uniform(-.10, .10, 17))) - self.sync
        # Subtract only the zero-start template to keep the common initial state.
        return self.anchor['control'] + decay * (trial-self.sync)

    def propose(self, mode, attempt, seed, rng):
        begin = time.perf_counter()
        started_calls = (self.path_calls, self.metric_calls)
        decay = .84 ** attempt
        template = self._offset(mode, decay, rng)
        projected = self.tangent @ rng.normal(size=self.tangent.shape[1])
        projected *= rng.uniform(.035, .14)*decay/max(1e-10, np.max(abs(projected)))
        lower, upper = self.robot.lower + 1e-6, self.robot.upper - 1e-6
        goal = np.clip(self.qf + projected, lower, upper)

        def evaluate(q):
            control = template + self.endpoint_lift * (q-self.qf)
            failure = _prior_shape_failure(self.robot, self.codec, control)
            if failure is not None:
                return control, None, None, None, failure
            residual, state, path = self._evaluate(control)
            return control, residual, state, path, None

        control, residual, state, path, failure = evaluate(goal)
        solves = 0
        for _ in range(self.config['terminal_updates']):
            if failure is not None or np.max(np.linalg.norm(residual.reshape(-1, 3), axis=1)) <= .48:
                break
            jac = self._jacobian(state)
            correction = -jac.T @ np.linalg.solve(jac @ jac.T + 15.*np.eye(len(residual)), residual)
            correction *= min(1., .10 / max(1e-10, np.max(abs(correction))))
            solves += 1
            for factor in (1., .4):
                proposed = np.clip(goal + factor*correction, lower, upper)
                candidate = evaluate(proposed)
                if candidate[-1] is None and np.linalg.norm(candidate[1]) < np.linalg.norm(residual):
                    goal = proposed
                    control, residual, state, path, failure = candidate
                    break
            else:
                break
        if failure is None and np.max(np.linalg.norm(residual.reshape(-1, 3), axis=1)) > .85:
            failure = 'OFFLINE_REFINEMENT_OUTSIDE_TERMINAL_TOLERANCE'
        report = None
        if failure is None:
            report = validate(Candidate(control, self.task.duration, seed), self.anchor['snapshot'], self.task,
                              self.prop, self.codec, self.anchor['geometry'], self.profile)
            if report['status'] != 'PLAN_VALID':
                failure = '+'.join(report.get('failures', [report['status']]))
        elapsed = time.perf_counter() - begin
        record = dict(path_type=mode, attempt=attempt, seed=seed, reason=failure, native_full_paths=self.path_calls-started_calls[0],
                      local_metrics=self.metric_calls-started_calls[1], solver_updates=solves, wall_seconds=elapsed,
                      validation=report, scaled_tip_residual=None if residual is None else residual.tolist())
        return control, path, record

    def describe_motion(self, control, states=None):
        if states is None:
            _, _, states = self._evaluate(control)
        return motion_signature(self.robot, self.codec, self.prop, self.grid, control, states=states)


def motion_signature(robot, codec, prop, grid, control, *, states=None):
    if states is None:
        states, _ = _native_paths(prop, codec, control, grid)
    bases = states[:, robot.base_qpos].copy()
    scratch = mujoco.MjData(robot.model)
    poses = []
    for state in states:
        scratch.qpos[:] = state
        mujoco.mj_kinematics(robot.model, scratch)
        poses.append([scratch.xpos[b] + (scratch.xmat[b].reshape(3, 3) @ TIP_OFFSET if i == 0 else 0.)
                      for i, b in enumerate(robot.tips)])
    q = codec.evaluate(codec.encode(control), grid)
    return dict(joints=q, base=bases, tips=np.asarray(poses))


def motion_differences(first, second):
    base_a, base_b = first['base'], second['base']
    same_sign_cosine = np.abs(np.sum(base_a[:, 3:]*base_b[:, 3:], axis=1))
    angle = 2. * np.arccos(np.clip(same_sign_cosine, 0., 1.))
    return dict(joint_path_max_rad=float(np.max(abs(first['joints']-second['joints']))),
                terminal_joint_max_rad=float(np.max(abs(first['joints'][-1]-second['joints'][-1]))),
                tip_path_max_m=float(np.max(np.linalg.norm(first['tips']-second['tips'], axis=-1))),
                base_path_max_translation_m=float(np.max(np.linalg.norm(base_a[:, :3]-base_b[:, :3], axis=1))),
                base_path_max_rotation_rad=float(angle.max()), terminal_base_rotation_rad=float(angle[-1]),
                terminal_base_translation_m=float(np.linalg.norm(base_a[-1, :3]-base_b[-1, :3])))
