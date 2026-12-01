import numpy as np

from ffgd.data import _joint_pair_control
from ffgd.trajectory import Boundary, BoundaryCodec, basis


def test_joint_pair_modes_share_both_rest_endpoints():
    start = np.linspace(-.2, .2, 17)
    goal = start + .3
    straight = _joint_pair_control(start, goal, 24)
    mode = _joint_pair_control(start, goal, 24, (.34, (start + goal) / 2 + .04))
    for control in (straight, mode):
        np.testing.assert_allclose(basis(24, [0., 12.], 12.) @ control, [start, goal], atol=1e-12)
        for order in (1, 2):
            np.testing.assert_allclose(basis(24, [0., 12.], 12., order) @ control, 0., atol=1e-12)
    assert np.max(np.abs(basis(24, np.linspace(0., 12., 41), 12.) @ (straight - mode))) > .035


def test_endpoint_origin_preserves_interior_and_exposes_terminal_correction():
    joints = tuple(range(17))
    initial = np.linspace(-.2, .2, 17)
    nominal = initial + .25
    limits = [Boundary(0., 0, joints, initial)]
    limits += [Boundary(t, k, joints, np.zeros(17)) for t in (0., 12.) for k in (1, 2)]
    codec = BoundaryCodec(24, 17, 12., limits, 'joint_endpoints', parameter_basis='interior_cosine',
                          nominal_joint_goal=nominal)
    zero = np.zeros(codec.free_dim)
    assert codec.free_dim == 323
    np.testing.assert_allclose(codec.decode(zero)[:-3], np.broadcast_to(initial, (21, 17)), atol=1e-12)
    np.testing.assert_allclose(codec.evaluate(zero, 12.), nominal, atol=1e-12)
    shift = zero.copy()
    shift[-17] = np.sqrt(3.) * .01
    np.testing.assert_allclose(codec.evaluate(shift, 12.) - nominal, np.r_[.01, np.zeros(16)], atol=1e-12)
    np.testing.assert_allclose(codec.evaluate(shift, [0., 12.], 1), 0., atol=1e-12)
    np.testing.assert_allclose(codec.encode(codec.decode(shift)), shift, atol=1e-12)
