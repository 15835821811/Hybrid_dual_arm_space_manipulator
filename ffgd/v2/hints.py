"""Public endpoint estimates for dual-tip world-pose tasks."""
from dataclasses import dataclass
import time

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import torch

from ..api import task_codec
from ..costs import rotation_log
from ..data import _joint_pair_fit_basis, _quintic_step
from ..guidance_metric import instantaneous_tip_jacobians
from ..physics import DifferentiableTree, tensor
from ..propagation import Propagator
from ..trajectory import knots


REFERENCE_MODES = ('synchronous', 'continuum_first', 'rigid_first', 'coordinated_reaction')
TIP_OFFSET = np.array([.0475, 0., 0.])


def terminal_pair(task):
    poses = sorted(task.poses, key=lambda pose: pose.tip)
    if (len(poses) != 2 or task.terminal_policy != 'zero_derivatives'
            or tuple(pose.tip for pose in poses) != (0, 1)
            or any(pose.time != task.duration or pose.frame != 'world'
                   or not pose.position_enabled or not pose.rotation_enabled for pose in poses)):
        raise ValueError('The endpoint estimator requires two complete world poses at the terminal time')
    return poses


def _fixed_base(robot, snapshot, poses, resolution):
    begin = time.perf_counter()
    data = robot.restore(snapshot)
    start = robot.Bplus @ data.qpos[robot.qpos_ids]
    calls = 0

    def residual(q):
        nonlocal calls
        calls += 1
        data.qpos[robot.qpos_ids] = robot.B @ q
        mujoco.mj_kinematics(robot.model, data)
        terms = []
        for pose in poses:
            body = robot.tips[pose.tip]
            rotation = data.xmat[body].reshape(3, 3)
            position = data.xpos[body] + (rotation @ TIP_OFFSET if pose.tip == 0 else 0.)
            terms.extend((position - pose.position) / pose.position_tolerance)
            terms.extend(Rotation.from_matrix(pose.rotation.T @ rotation).as_rotvec() / pose.rotation_tolerance)
        return np.r_[terms, .08 * (q - start) / .4]

    lower, upper = robot.lower + 1e-6, robot.upper - 1e-6
    result = least_squares(residual, np.clip(start, lower, upper), bounds=(lower, upper), max_nfev=90,
                           ftol=1e-7, xtol=1e-7, gtol=1e-7)
    goal = result.x if resolution is None else np.round(result.x / resolution) * resolution
    goal = np.clip(goal, robot.lower, robot.upper)
    error = residual(goal)[:12].reshape(2, 6)
    return dict(goal=goal.tolist(), residual=error.tolist(),
                position_error_m=[float(np.linalg.norm(row[:3]) * p.position_tolerance) for row, p in zip(error, poses)],
                rotation_error_rad=[float(np.linalg.norm(row[3:]) * p.rotation_tolerance) for row, p in zip(error, poses)],
                forward_kinematics_calls=calls, solver_cost_reported=float(result.cost),
                wall_seconds=time.perf_counter() - begin)


def reference_controls(codec, start, goal, mode='synchronous', reaction=None):
    """Fit the reference in the existing spline basis with exact endpoint derivatives."""
    phase, design, fit = _joint_pair_fit_basis(codec.n)
    times = np.broadcast_to(phase[:, None], (len(phase), codec.dof)).copy()
    if mode in ('continuum_first', 'rigid_first'):
        lead, trail = (slice(10), slice(10, None)) if mode == 'continuum_first' else (slice(10, None), slice(10))
        times[:, lead] = np.clip(times[:, lead] / .86, 0., 1.)
        times[:, trail] = np.clip((times[:, trail] - .14) / .86, 0., 1.)
    elif mode not in REFERENCE_MODES:
        raise ValueError(f'Unknown endpoint reference {mode}')
    fit_backend = np.asarray if isinstance(goal, np.ndarray) else tensor
    first = fit_backend(codec.offset.reshape(codec.n, codec.dof)[:3])
    if isinstance(goal, np.ndarray):
        last = np.broadcast_to(goal, first.shape)
        concatenate = np.concatenate
    else:
        last = goal.expand_as(first)
        concatenate = torch.cat
    curve = fit_backend(start) + fit_backend(_quintic_step(times)) * (goal - fit_backend(start))
    if mode == 'coordinated_reaction':
        curve = curve + fit_backend((4. * phase * (1. - phase))[:, None] ** 3 * reaction)
    interior = fit_backend(fit) @ (curve - fit_backend(design[:, :3]) @ first - fit_backend(design[:, -3:]) @ last)
    return concatenate((first, interior, last))


@dataclass
class EstimateCosts:
    energy_evaluations: int = 0
    gradient_evaluations: int = 0
    local_metric_refreshes: int = 0
    momentum_mass_row_evaluations: int = 0


class PathEndpoint:
    def __init__(self, robot, snapshot, task, intervals):
        self.robot = robot
        self.poses = terminal_pair(task)
        self.codec = task_codec(robot, snapshot, task, 24, origin='initial_position',
                                parameter_basis='interior_cosine')
        tree = DifferentiableTree(robot)
        tree.use_momentum_mass_rows = tree.use_batched_bodyframe_momentum = True
        self.prop = Propagator(tree, snapshot, target_force_pulses=task.target_force_pulses)
        self.grid = np.unique(np.r_[np.linspace(0., task.duration, intervals+1), knots(24)*task.duration])
        self.offset, self.nullspace = tensor(self.codec.offset), tensor(self.codec.N)
        self.native = robot.restore(snapshot)
        self.targets = [(tensor(p.position), tensor(p.rotation)) for p in self.poses]
        self.scales = [(p.position_tolerance, p.rotation_tolerance) for p in self.poses]
        self.costs = EstimateCosts()
        self.lower, self.upper = tensor(robot.lower), tensor(robot.upper)

    def local_metric(self, state):
        self.costs.local_metric_refreshes += 1
        self.native.qpos[:] = state if isinstance(state, np.ndarray) else state.detach().numpy()
        jacobians, velocity_map = instantaneous_tip_jacobians(self.robot, self.native)
        rows = [np.vstack((jac[:3] / pos, (pose.rotation.T @ jac[3:]) / rot))
                for jac, pose, (pos, rot) in zip(jacobians, self.poses, self.scales)]
        return np.vstack(rows), velocity_map

    def evaluate(self, goal, mode, reaction):
        loss, state, report, _ = self._evaluate(goal, mode, reaction)
        return loss, state, report

    def _evaluate(self, goal, mode, reaction):
        self.costs.energy_evaluations += 1
        self.costs.momentum_mass_row_evaluations += 2 * len(self.grid) - 1
        control = reference_controls(self.codec, self.prop.initial_q, goal, mode, reaction)
        free = (control.reshape(-1) - self.offset) @ self.nullspace
        path = self.prop.rollout(self.codec, free, grid=self.grid)
        state, velocity = path['qpos'][-1], path['velocity'][-1]
        kin = self.prop.tree.kinematics(state)
        terminal = []
        tips = []
        for pose, (target_position, target_rotation), (p_scale, r_scale) in zip(self.poses, self.targets, self.scales):
            body = self.robot.tips[pose.tip]
            rotation = kin['rotation'][body]
            position = kin['position'][body] + (rotation @ tensor(TIP_OFFSET) if pose.tip == 0 else 0.)
            linear = position - target_position
            angular = rotation_log(target_rotation.T @ rotation)
            terminal.extend((linear / p_scale, angular / r_scale))
            tips.append(dict(tip=pose.tip, position_error_m=float(linear.detach().norm()),
                             rotation_error_rad=float(angular.detach().norm())))
        residual = torch.cat(terminal)
        margin = torch.minimum(control - self.lower, self.upper - control)
        joint_margin = float(margin.detach().min())
        loss = .5 * residual.square().sum() + 1e4 * torch.relu(-margin).square().sum()
        report = dict(goal=goal.detach().tolist(), path_type=mode, joint_clearance_rad=joint_margin,
                      base_pose=state[self.robot.base_qpos].detach().tolist(),
                      base_velocity=velocity[self.robot.base_dofs].detach().tolist(),
                      terminal_residual=residual.detach().tolist(), tips=tips, loss=float(loss.detach()))
        return loss, state, report, residual

    def step(self, previous_goal, mode, reaction, trust_radius, damping, trial_scales, metric=None):
        self.costs.gradient_evaluations += 1
        goal = tensor(previous_goal).requires_grad_(True)
        loss, terminal, initial = self.evaluate(goal, mode, reaction)
        gradient, = torch.autograd.grad(loss, goal)
        gradient = gradient.detach().numpy()
        jacobian = self.local_metric(terminal)[0] if metric is None else metric
        direction = -np.linalg.solve(jacobian.T @ jacobian + damping*np.eye(len(goal)), gradient)
        direction *= min(1., trust_radius / max(1e-12, np.max(abs(direction))))
        report = initial
        trials = []
        with torch.no_grad():
            for scale in trial_scales:
                next_goal = np.clip(np.asarray(previous_goal) + scale * direction, self.robot.lower, self.robot.upper)
                if np.array_equal(next_goal, previous_goal):
                    break
                _, _, trial = self.evaluate(tensor(next_goal), mode, reaction)
                predicted = float(-gradient @ (next_goal - previous_goal))
                actual = initial['loss'] - trial['loss']
                accept = actual > 0. and (predicted <= 0. or actual >= .05 * predicted)
                trials.append(dict(scale=scale, predicted_decrease=predicted, actual_decrease=actual, accepted=accept))
                if accept:
                    report = trial
                    break
        return dict(report, initial=initial, gradient_norm=float(np.linalg.norm(gradient)), trials=trials)


def estimate_endpoint(robot, snapshot, task, *, intervals, resolution=None, trust_radius=.14, damping=12.,
                      trial_scales=(1., .35), refinements=1):
    """Evaluate multiple complete free-floating references starting at public fixed-base IK."""
    started = time.perf_counter()
    poses = terminal_pair(task)
    fixed = _fixed_base(robot, snapshot, poses, resolution)
    solver = PathEndpoint(robot, snapshot, task, intervals)
    start, goal = solver.prop.initial_q, np.asarray(fixed['goal'])
    rows = []
    for mode in REFERENCE_MODES:
        before = vars(solver.costs).copy()
        begin = time.perf_counter()
        metric, reaction = None, None
        if mode == 'coordinated_reaction':
            metric, velocity_map = solver.local_metric(solver.prop.qpos.numpy())
            coupling = velocity_map[robot.base_dofs]
            offset = .25 * (goal - start) * np.r_[np.ones(10), -np.ones(7)]
            base_response = coupling @ offset
            correction = -coupling.T @ np.linalg.solve(coupling @ coupling.T + 1e-5*np.eye(6), base_response)
            reaction = offset + correction
            reaction *= min(1., .12 / max(1e-12, np.max(abs(reaction))))
        row = solver.step(goal, mode, reaction, trust_radius, damping, trial_scales, metric)
        rows.append(dict(row, reaction_rad=None if reaction is None else reaction.tolist(),
                         costs={key: value-before[key] for key, value in vars(solver.costs).items()},
                         wall_seconds=time.perf_counter()-begin))
    order = lambda row: (row['joint_clearance_rad'] < -1e-9, row['loss'])
    best = min(rows, key=order)
    for refinement in range(refinements):
        before = vars(solver.costs).copy()
        begin = time.perf_counter()
        reaction = best['reaction_rad']
        row = solver.step(best['goal'], best['path_type'], None if reaction is None else np.asarray(reaction),
                          trust_radius, damping, trial_scales)
        rows.append(dict(row, reaction_rad=reaction, refinement=refinement+1,
                         costs={key: value-before[key] for key, value in vars(solver.costs).items()},
                         wall_seconds=time.perf_counter()-begin))
        best = min(rows, key=order)
    return dict(schema='public_endpoint_v1', fixed=fixed, chosen=best, hypotheses=rows,
                costs=vars(solver.costs), grid_points=len(solver.grid),
                wall_seconds=time.perf_counter()-started)


def endpoint_jacobian(residual, goal):
    """Differentiate all 12 scaled world-pose residuals through the same path."""
    basis = torch.eye(residual.numel(), dtype=residual.dtype, device=residual.device)
    jacobian, = torch.autograd.grad(residual, goal, grad_outputs=basis, is_grads_batched=True)
    return jacobian.detach().numpy()


def synchronous_hints(robot, snapshot, task, *, intervals, resolution, trust_radius, damping, trial_scales,
                      max_updates, max_trials, minimum_relative_improvement):
    """Pair fixed-base IK with bounded 17D least squares on one public reference."""
    if not (0 < max_updates <= 4 and 0 < max_trials <= 8 and 1 <= len(trial_scales) <= 2
            and all(0 < scale <= 1 for scale in trial_scales) and damping > 0 and trust_radius > 0
            and resolution > 0 and 0 <= minimum_relative_improvement < 1):
        raise ValueError('Invalid synchronous endpoint estimator budget, bounds, or quantization')

    started = time.perf_counter()
    poses = terminal_pair(task)
    fixed = _fixed_base(robot, snapshot, poses, resolution)
    solver = PathEndpoint(robot, snapshot, task, intervals)
    mode = 'synchronous'

    def evaluate(q):
        coordinate = tensor(q).requires_grad_(True)
        _, _, report, residual = solver._evaluate(coordinate, mode, None)
        return coordinate, residual, report

    def with_reference(report):
        goal = np.asarray(report['goal'])
        control = reference_controls(solver.codec, solver.prop.initial_q, goal, mode)
        return dict(report, reference_control_rad=control.tolist(), duration_seconds=task.duration)

    def within_pose_limits(report):
        errors = np.asarray(report['terminal_residual']).reshape(2, 2, 3)
        return bool(np.all(np.linalg.norm(errors, axis=-1) <= 1.))

    initial_timer = time.perf_counter()
    q, residual, initial = evaluate(fixed['goal'])
    initial_seconds = time.perf_counter() - initial_timer
    initial_mass_rows = solver.costs.momentum_mass_row_evaluations
    current = initial
    trials, steps = [], []
    termination = 'UPDATE_LIMIT'
    for _ in range(max_updates):
        if within_pose_limits(current) and current['joint_clearance_rad'] >= -1e-9:
            termination = 'WITHIN_TASK_TOLERANCE'
            break
        if solver.costs.energy_evaluations - 1 >= max_trials:
            termination = 'TRIAL_LIMIT'
            break
        jacobian = endpoint_jacobian(residual, q)
        current_q = q.detach().numpy()
        error = residual.detach().numpy()
        row = dict(jacobian_shape=list(jacobian.shape), accepted=False, trial_count=0)
        steps.append(row)
        if not np.isfinite(jacobian).all() or not np.isfinite(error).all():
            termination = 'NONFINITE_ENDPOINT_JACOBIAN'
            break
        try:
            direction = np.linalg.solve(jacobian.T @ jacobian + damping * np.eye(len(q)), -jacobian.T @ error)
        except np.linalg.LinAlgError:
            termination = 'SINGULAR_DAMPED_ENDPOINT_SYSTEM'
            break
        direction *= min(1., trust_radius / max(1e-12, np.max(np.abs(direction))))
        for scale in trial_scales:
            if solver.costs.energy_evaluations - 1 >= max_trials:
                break
            trial_goal = np.clip(np.round((current_q + scale * direction) / resolution) * resolution,
                                 robot.lower, robot.upper)
            change = float(np.max(np.abs(trial_goal - current_q)))
            if change <= 1e-12 or change > trust_radius + 1e-12:
                continue
            next_q, next_residual, report = evaluate(trial_goal)
            row['trial_count'] += 1
            accepted = bool(report['joint_clearance_rad'] >= -1e-9 and report['loss'] < current['loss'])
            trials.append(dict(update=len(steps), scale=scale, maximum_joint_change_rad=change,
                               loss=report['loss'], accepted=accepted))
            if accepted:
                q, residual, current = next_q, next_residual, report
                row['accepted'] = True
                break
        if not row['accepted']:
            termination = 'NO_ACCEPTABLE_TRIAL'
            break

    relative_improvement = (initial['loss'] - current['loss']) / max(initial['loss'], 1e-12)
    improved = current is not initial and relative_improvement >= minimum_relative_improvement
    chosen = current if improved else initial
    receipt = dict(schema='ffgd_public_synchronous_endpoint_v2', quantization_rad=resolution,
                   fixed=fixed, h0=with_reference(initial), h1=with_reference(chosen),
                   status='H1_USED' if improved else 'H0_FALLBACK', termination=termination,
                   attempted_improvement=relative_improvement, final_iterate_loss=current['loss'],
                   updates=steps, trials=trials, grid_points=len(solver.grid),
                   costs=dict(initial_path_evaluations=1,
                              trial_path_evaluations=solver.costs.energy_evaluations - 1,
                              jacobian_evaluations=len(steps), residual_adjoint_rows=12 * len(steps),
                              propagation_mass_rows=solver.costs.momentum_mass_row_evaluations,
                              h0_reference_mass_rows=initial_mass_rows),
                   h0_reference_seconds=initial_seconds, wall_seconds=time.perf_counter() - started)
    receipt['h1_over_h0_fixed_ik_wall_seconds'] = receipt['wall_seconds'] - fixed['wall_seconds']
    return receipt
