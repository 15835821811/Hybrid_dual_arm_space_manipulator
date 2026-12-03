from dataclasses import replace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ffgd.conditioning import JOINT_ENDPOINT_SCHEMA, encode_condition
from ffgd.contracts import BoxObstacle, PoseConstraint, SceneSpec, SphereObstacle, TaskSpec
from ffgd.model_io import normalize_condition
from ffgd.robot import Robot
from ffgd.v2.dataset import _join
from ffgd.v2.task_condition import EndpointHint, HINT_MASK_COLUMN, encode_task


def _case(frame=Rotation.identity(), shift=np.zeros(3)):
    local_rotation = Rotation.from_rotvec([.15, .2, -.1]).as_matrix()
    scene = SceneSpec(boxes=(BoxObstacle(shift + frame.apply([.5, .9, -.3]), [.1, .2, .3],
                                        frame.as_matrix() @ local_rotation),),
                      spheres=(SphereObstacle(shift + frame.apply([.2, -.6, .8]), .04),))
    robot = Robot(scene=scene)
    data = robot.new_data()
    target = robot.model.joint(robot.spec.target_free_joint_name)
    transform = frame.as_matrix()
    for start in (robot.base_qpos[0], int(target.qposadr[0])):
        data.qpos[start:start+3] = shift + frame.apply(data.qpos[start:start+3])
        previous = Rotation.from_quat(data.qpos[start+3:start+7][[1, 2, 3, 0]])
        data.qpos[start+3:start+7] = (frame * previous).as_quat()[[3, 0, 1, 2]]
    data.qvel[robot.base_dofs[:3]] = frame.apply([.014, .012, -.013])
    data.qvel[robot.base_dofs[3:]] = [.011, -.019, .014]
    mujoco.mj_forward(robot.model, data)
    duration = 5.5
    poses = tuple(PoseConstraint(duration, tip, shift + frame.apply(target), transform @ local_rotation,
                                 .005, np.deg2rad(1.)) for tip, target in enumerate(([.7, .8, .6], [-.5, .3, .9])))
    snapshot = robot.snapshot(data)
    p = frame.apply([1., .5, -.13])
    momentum = np.r_[p, frame.apply([-.7, 1.3, .15]) + np.cross(shift, p)]
    return robot, snapshot, TaskSpec(duration, poses), momentum


def test_world_targets_obstacles_and_momentum_transform_into_initial_base_frame():
    base = _case()
    moved = _case(Rotation.from_rotvec([.3, -.4, .2]), np.array([1.4, -.8, .7]))
    original_tokens, moved_tokens = (encode_task(*case, hint=None) for case in (base, moved))
    np.testing.assert_allclose(original_tokens[3:], moved_tokens[3:], atol=2e-7, rtol=0.)
    np.testing.assert_allclose(original_tokens[2, 16:28], moved_tokens[2, 16:28], atol=2e-7, rtol=0.)
    initial = base[0].restore(base[1])
    mujoco.mj_kinematics(base[0].model, initial)
    local = initial.xmat[base[0].base_body].reshape(3, 3).T
    for token, target in zip(original_tokens[4:6], base[2].poses):
        local_rotation = local @ target.rotation
        first, second = token[16:22].reshape(2, 3)
        represented = np.column_stack((first, second, np.cross(first, second)))
        np.testing.assert_allclose(represented, local_rotation, atol=2e-7, rtol=0.)
        np.testing.assert_allclose(token[22:24], [.005, np.deg2rad(1.)], atol=1e-8, rtol=0.)


def test_condition_views_padding_normalization_and_legacy_loading():
    robot, snapshot, task, momentum = _case()
    q0 = robot.spec.planner_zero
    hint = EndpointHint(q0+.012, .007, .015, .15)
    both = encode_task(robot, snapshot, task, momentum, hint)
    exact = encode_task(robot, snapshot, task, momentum, hint, 'world_only')
    joint = encode_task(robot, snapshot, task, momentum, hint, 'hint_only')
    np.testing.assert_array_equal(both[:-1], exact[:-1])
    assert both[-1, HINT_MASK_COLUMN] == joint[-1, HINT_MASK_COLUMN] == 1
    assert exact[-1, HINT_MASK_COLUMN] == 0
    assert not np.any(joint[:, 3])
    packed = _join([dict(tokens=tokens[None], padding=np.zeros((1, len(tokens)), bool)) for tokens in (both, joint)])
    assert int(packed['padding'].sum()) == len(both)-len(joint) == 2
    mean = np.broadcast_to(np.linspace(-1., 1., 32), (9, 32))
    scale = np.broadcast_to(np.linspace(.4, 1.6, 32), (9, 32))
    normalized = normalize_condition(packed['tokens'], packed['padding'],
                                     dict(condition_mean=mean, condition_scale=scale), 'cpu')
    normalized_tokens = normalized['tokens'].numpy()
    assert not np.any(normalized_tokens[packed['padding']])
    kind = packed['tokens'][..., :9].argmax(-1)
    reconstructed = normalized_tokens * scale[kind] + mean[kind]
    np.testing.assert_allclose(reconstructed[~packed['padding']], packed['tokens'][~packed['padding']], atol=5e-7, rtol=0.)
    legacy = encode_condition(robot, snapshot, replace(task, nominal_joint_goal=q0), momentum,
                              schema=JOINT_ENDPOINT_SCHEMA)
    assert legacy.shape[-1] == 32
