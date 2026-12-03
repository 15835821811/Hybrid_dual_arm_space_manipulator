import numpy as np
import mujoco
import pytest
import torch

from ffgd.api import boundary_codec
from ffgd.contracts import PoseConstraint, TaskSpec
from ffgd.data import _joint_pair_control
from ffgd.physics import DifferentiableTree, tensor
from ffgd.propagation import Propagator
from ffgd.robot import Robot
from ffgd.v2.hints import (REFERENCE_MODES, TIP_OFFSET, PathEndpoint, estimate_endpoint, reference_controls,
                           synchronous_hints)
from ffgd.v2.task_condition import EndpointHint, HINT_MASK_COLUMN, encode_task, residual_codec


@pytest.fixture(scope='module')
def terminal_problem():
    torch.set_num_threads(1)
    robot = Robot()
    start = robot.new_data()
    twist = np.zeros(robot.model.nv)
    twist[robot.base_dofs] = [.04, -.13, .08, .26, .04, -.06]
    mujoco.mj_integratePos(robot.model, start.qpos, twist, 1.)
    snapshot = robot.snapshot(start)
    duration = 7.
    codec = boundary_codec(robot, snapshot, duration, 24, origin='initial_position', parameter_basis='interior_cosine')
    prop = Propagator(DifferentiableTree(robot), snapshot)
    rng = np.random.default_rng(11317)
    q0 = prop.initial_q
    qf = np.clip(q0 + rng.uniform(-.40, .40, 17), robot.lower + .02, robot.upper - .02)
    free = codec.encode(_joint_pair_control(q0, qf, 24))
    states, _ = prop.native_rollout(codec, free, 120)
    terminal = robot.new_data()
    terminal.qpos[:] = states[-1]
    mujoco.mj_kinematics(robot.model, terminal)
    poses = []
    for tip, body in enumerate(robot.tips):
        rotation = terminal.xmat[body].reshape(3, 3)
        position = terminal.xpos[body] + (rotation @ TIP_OFFSET if tip == 0 else 0.)
        poses.append(PoseConstraint(duration, tip, position, rotation, .005, np.deg2rad(1.)))
    return robot, snapshot, TaskSpec(duration, tuple(poses)), codec, q0, qf


def test_reference_modes_preserve_323_coordinates_and_rest_boundaries(terminal_problem):
    _, _, _, codec, q0, qf = terminal_problem
    controls = [reference_controls(codec, q0, qf, mode, np.full(17, .025)) for mode in REFERENCE_MODES]
    for control in controls:
        assert codec.encode(control).shape == (323,)
        np.testing.assert_allclose(control[:3], np.broadcast_to(q0, (3, len(q0))), atol=1e-14, rtol=0.)
        np.testing.assert_array_equal(control[-3:], np.broadcast_to(qf, (3, len(qf))))
    assert len({control.tobytes() for control in controls}) == 4


def test_endpoint_gradient_and_native_terminal_agree(terminal_problem):
    robot, snapshot, task, _, q0, qf = terminal_problem
    solver = PathEndpoint(robot, snapshot, task, 18)
    goal = tensor(.85 * qf + .15 * q0).requires_grad_(True)
    loss, state, _ = solver.evaluate(goal, 'continuum_first', None)
    gradient, = torch.autograd.grad(loss, goal)
    direction = np.random.default_rng(110).normal(size=17)
    direction /= np.linalg.norm(direction)
    eps = 2e-5
    with torch.no_grad():
        plus = solver.evaluate(goal + eps*tensor(direction), 'continuum_first', None)[0]
        minus = solver.evaluate(goal - eps*tensor(direction), 'continuum_first', None)[0]
    np.testing.assert_allclose(float(gradient @ tensor(direction)), float((plus-minus)/(2*eps)), rtol=2e-5)
    control = reference_controls(solver.codec, q0, goal.detach().numpy(), 'continuum_first')
    states, _ = solver.prop.native_rollout(solver.codec, solver.codec.encode(control), len(solver.grid)-1, solver.grid)
    np.testing.assert_allclose(state.detach().numpy(), states[-1], atol=1e-10)


def test_public_estimate_keeps_exact_propagation_billing(terminal_problem):
    robot, snapshot, task, _, _, _ = terminal_problem
    estimate = estimate_endpoint(robot, snapshot, task, intervals=18)
    assert set(item['path_type'] for item in estimate['hypotheses']) == set(REFERENCE_MODES)
    assert estimate['costs']['gradient_evaluations'] == estimate['costs']['local_metric_refreshes'] == 5
    for key, total in estimate['costs'].items():
        assert sum(item['costs'][key] for item in estimate['hypotheses']) == total
    expected_mass_rows = estimate['costs']['energy_evaluations'] * (2 * estimate['grid_points'] - 1)
    assert estimate['costs']['momentum_mass_row_evaluations'] == expected_mass_rows
    assert estimate['fixed']['forward_kinematics_calls'] > 0
    sync = estimate['hypotheses'][0]
    assert estimate['chosen']['loss'] < sync['initial']['loss']


def test_synchronous_damped_least_squares_is_bounded_and_uses_public_targets(terminal_problem):
    robot, snapshot, task, _, _, _ = terminal_problem
    estimate = synchronous_hints(robot, snapshot, task, intervals=24, resolution=.005, trust_radius=.14,
                                 damping=12., trial_scales=(1., .35), max_updates=4, max_trials=8,
                                 minimum_relative_improvement=.02)
    assert estimate['status'] == 'H1_USED'
    assert estimate['h1']['loss'] < estimate['h0']['loss']
    assert estimate['fixed']['goal'] == estimate['h0']['goal']
    assert all(step['jacobian_shape'] == [12, 17] for step in estimate['updates'])
    assert estimate['costs']['jacobian_evaluations'] <= 4
    assert estimate['costs']['initial_path_evaluations'] == 1
    assert estimate['costs']['trial_path_evaluations'] == len(estimate['trials']) <= 8
    assert estimate['costs']['propagation_mass_rows'] == (1 + len(estimate['trials'])) * (2 * estimate['grid_points'] - 1)
    assert max(trial['maximum_joint_change_rad'] for trial in estimate['trials']) <= .14 + 1e-12
    for hint in (estimate['h0'], estimate['h1']):
        assert hint['path_type'] == 'synchronous'
        assert np.asarray(hint['reference_control_rad']).shape == (24, 17)
        np.testing.assert_allclose(np.asarray(hint['goal']) / .005, np.round(np.asarray(hint['goal']) / .005), atol=1e-12)


def test_hint_mask_changes_encoder_and_the_same_residual_reference(terminal_problem):
    robot, snapshot, task, codec, q0, qf = terminal_problem
    hint = EndpointHint(qf, .004, .01, .2)
    physical = _joint_pair_control(q0, qf, 24)
    visible = residual_codec(robot, snapshot, task, hint)
    absent = residual_codec(robot, snapshot, task, hint, mask=False)
    h = Propagator(DifferentiableTree(robot), snapshot).H.numpy()
    active = encode_task(robot, snapshot, task, h, hint)
    masked = encode_task(robot, snapshot, task, h, hint, mask=False)
    np.testing.assert_array_equal(active[:-1], masked[:-1])
    assert active[-1, HINT_MASK_COLUMN] == 1 and masked[-1, HINT_MASK_COLUMN] == 0
    np.testing.assert_allclose(visible.encode(physical), np.zeros(323), atol=1e-12, rtol=0.)
    np.testing.assert_allclose(absent.offset.reshape(24, 17), np.broadcast_to(q0, (24, 17)), atol=1e-12, rtol=0.)
    assert np.linalg.norm(absent.encode(physical)[-17:]) > .1
    np.testing.assert_allclose(visible.decode(visible.encode(physical)), absent.decode(absent.encode(physical)), atol=1e-12)
    np.testing.assert_array_equal(absent.N, codec.N)
