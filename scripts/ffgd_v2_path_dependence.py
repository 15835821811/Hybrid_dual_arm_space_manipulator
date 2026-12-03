"""Measure path-induced terminal pose shifts at fixed joint endpoints on sealed V2 labels."""
import argparse
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ffgd.api import task_codec
from ffgd.contracts import Candidate
from ffgd.geometry import Geometry
from ffgd.orchestration import atomic_json
from ffgd.physics import DifferentiableTree
from ffgd.problem_io import load_problem
from ffgd.propagation import Propagator
from ffgd.validation import validate
from ffgd.v2.hints import TIP_OFFSET, terminal_pair
from ffgd.v2.history import check_digest, digest, read_json
from ffgd.v2.task_condition import COORDINATE_PARTITION


REQUIRED = {'direct_roomy', 'path_dependent', 'tight_clearance', 'active_dynamics'}


def _examples(dataset):
    selected = {}
    for shard in range(3):
        path = dataset/'shards'/f'chunk_{shard:03d}.json'
        descriptor = read_json(path)
        for family, expected in zip(descriptor['families'], descriptor['family_receipts_sha256'], strict=True):
            receipt = dataset/'families'/family/'family.json'
            check_digest(receipt, expected)
            row = read_json(receipt)
            group = row['slot']['profile']
            if group in REQUIRED and group not in selected and row['kept'] >= 2:
                selected[group] = (receipt, row, path)
    if set(selected) != REQUIRED:
        raise ValueError('Path diagnostic requires a multimode family in each of the four profiles')
    return list(selected.values())


def _forward(prop, codec, z, scratch, intervals):
    positions, velocities = prop.native_rollout(codec, z, intervals)
    robot = prop.robot
    scratch.qpos[:] = positions[-1]
    scratch.qvel[:] = velocities[-1]
    mujoco.mj_kinematics(robot.model, scratch)
    rotations = scratch.xmat.reshape(-1, 3, 3)
    tips = scratch.xpos[robot.tips].copy()
    tip_rotations = rotations[robot.tips].copy()
    tips[0] += tip_rotations[0] @ TIP_OFFSET
    base = robot.base_body
    return tips, tip_rotations, scratch.xpos[base].copy(), rotations[base].copy()


def _residual(terminal, goals):
    positions, rotations = terminal[:2]
    return np.concatenate([np.r_[(pos-goal.position)/goal.position_tolerance,
                                Rotation.from_matrix(goal.rotation.T @ rot).as_rotvec()/goal.rotation_tolerance]
                           for pos, rot, goal in zip(positions, rotations, goals, strict=True)])


def _pose_summary(vector, goals):
    residual = vector.reshape(2, 6)
    return [dict(tip=goal.tip, position_mm=1e3*np.linalg.norm(row[:3])*goal.position_tolerance,
                 orientation_deg=np.degrees(np.linalg.norm(row[3:])*goal.rotation_tolerance))
            for row, goal in zip(residual, goals, strict=True)]


def run(dataset, output):
    torch.set_num_threads(1)
    protocol_file = dataset/'protocol.json'
    protocol = read_json(protocol_file)
    profile_path = ROOT/'configs/ffgd/numerical_profile_v1.json'
    check_digest(profile_path, protocol['immutable_inputs']['profile_sha256'])
    profile = read_json(profile_path)
    rows, inputs = [], {}
    stress_key, stress = None, None
    first_terminal = COORDINATE_PARTITION[0]
    for receipt, row, shard in _examples(dataset):
        public = receipt.parent/'public/problem.json'
        state = public.parent/'initial_state.npz'
        labels = receipt.parent/'offline/learning_views.npz'
        inputs.update({str(receipt): digest(receipt), str(shard): digest(shard)})
        for path, key in ((public, 'public_problem_sha256'), (state, 'public_initial_sha256'), (labels, 'dataset_sha256')):
            check_digest(path, row[key])
            inputs[str(path)] = row[key]
        robot, snapshot, task, _ = load_problem(public)
        codec = task_codec(robot, snapshot, task, 24, origin='initial_position', parameter_basis='interior_cosine')
        prop = Propagator(DifferentiableTree(robot), snapshot)
        scratch = robot.restore(snapshot)
        with np.load(labels, allow_pickle=False) as data:
            z = codec.encode(data['control'])
        goals = terminal_pair(task)
        baseline = _forward(prop, codec, z[0], scratch, 192)
        baseline_coarse = _forward(prop, codec, z[0], scratch, 96)
        ends = [0., task.duration]
        joint_ends = codec.evaluate(z[0], ends)
        sample_grid = np.linspace(*ends, 65)
        original_path = codec.evaluate(z[0], sample_grid)
        for index, mode in enumerate(row['modes'][1:], start=1):
            matched = z[index].copy()
            matched[first_terminal:] = z[0, first_terminal:]
            maximum_endpoint_error = np.max(abs(codec.evaluate(matched, ends) - joint_ends))
            boundary = max(np.max(abs(codec.evaluate(matched, ends, order))) for order in (1, 2))
            if maximum_endpoint_error > 1e-12 or boundary > 1e-10:
                raise ValueError(f'Equal joint-endpoint intervention violates the spline boundary: {receipt}')
            terminal = _forward(prop, codec, matched, scratch, 192)
            coarse = _forward(prop, codec, matched, scratch, 96)
            tip_shift = 1e3*np.linalg.norm(terminal[0]-baseline[0], axis=1)
            shift_coarse = 1e3*np.linalg.norm(coarse[0]-baseline_coarse[0], axis=1)
            local = (terminal[0]-terminal[2]) @ terminal[3]
            baseline_local = (baseline[0]-baseline[2]) @ baseline[3]
            local_position_error = np.max(abs(local-baseline_local))
            local_orientation_error = np.max(abs(terminal[3].T @ terminal[1] - baseline[3].T @ baseline[1]))
            if max(local_position_error, local_orientation_error) > 1e-10:
                raise ValueError(f'Tip pose relative to the base changed at the fixed joint endpoints: {receipt}')
            residual = _residual(terminal, goals)
            key = float(np.linalg.norm(residual))
            family = row['slot']['id']
            rows.append(dict(family=family, profile=row['slot']['profile'], seed=mode['seed'], mode=mode['mode'],
                             maximum_joint_endpoint_error_rad=maximum_endpoint_error,
                             maximum_endpoint_derivative=boundary, base_relative_tip_position_error_m=local_position_error,
                             base_relative_tip_rotation_matrix_error=local_orientation_error,
                             max_joint_path_difference_rad=np.max(abs(codec.evaluate(matched, sample_grid)-original_path)),
                             tip_world_shift_mm=tip_shift.tolist(),
                             tip_world_shift_orientation_deg=np.degrees(Rotation.from_matrix(
                                 baseline[1].transpose((0, 2, 1))@terminal[1]).magnitude()).tolist(),
                             terminal_base_translation_mm=1e3*np.linalg.norm(terminal[2]-baseline[2]),
                             terminal_base_rotation_deg=np.degrees(Rotation.from_matrix(
                                 baseline[3].T@terminal[3]).magnitude()),
                             tip_shift_grid_change_mm=np.max(abs(tip_shift-shift_coarse)),
                             published_goal_error=_pose_summary(residual, goals)))
            if stress_key is None or key > stress_key:
                stress_key, stress = key, (family, mode['seed'], robot, snapshot, task, codec, prop, matched)

    family, seed, robot, snapshot, task, codec, prop, z = stress
    scratch = robot.restore(snapshot)
    goals = terminal_pair(task)

    def residual(z):
        return _residual(_forward(prop, codec, z, scratch, 192), goals)

    before = residual(z)
    stencil = np.eye(codec.free_dim)[first_terminal:]
    eps = 1e-5
    jacobian = np.column_stack([(residual(z+eps*direction)-residual(z-eps*direction))/(2*eps) for direction in stencil])
    step = np.zeros_like(z)
    step[first_terminal:] = np.linalg.lstsq(jacobian, -before, rcond=None)[0]
    size = np.max(abs(codec.decode(z+step)-codec.decode(z)))
    step *= min(1., .05/max(1e-12, size))
    after = residual(z+step)
    geometry = Geometry(robot)
    certificates = [validate(Candidate(codec.decode(value), task.duration, seed),
                             snapshot, task, prop, codec, geometry, profile) for value in (z, z+step)]
    if not all(report['input_unchanged'] for report in certificates):
        raise ValueError('Mechanism diagnostic validation modified an input')
    for path, expected in inputs.items():
        check_digest(path, expected)
    atomic_json(output, dict(scope='SEALED_TRAIN_SAME_JOINT_ENDPOINT_COUNTERFACTUAL',
                             selection='first multimode family in each profile from shards 000 to 002, all retained non-anchor trajectories',
                             figure_of_merit='base-coupled world pose at fixed joint endpoints, followed by one terminal-only local diagnostic',
                             formal_gate_credit=False, dataset_protocol_sha256=digest(protocol_file),
                             source_sha256=digest(__file__), input_sha256=inputs, variants=rows,
                             correction=dict(selection='largest pre-step tolerance-scaled residual among the listed variants',
                                             family=family, seed=seed, grid_intervals=192, finite_difference_rad=eps,
                                             terminal_jacobian_singular_values=np.linalg.svd(jacobian, compute_uv=False).tolist(),
                                             terminal_jacobian_rank=int(np.linalg.matrix_rank(jacobian)),
                                             control_step_rad=np.max(abs(codec.decode(z+step)-codec.decode(z))),
                                             before_tip_errors=_pose_summary(before, goals), after_tip_errors=_pose_summary(after, goals),
                                             before_scaled_residual_norm=np.linalg.norm(before),
                                             after_scaled_residual_norm=np.linalg.norm(after), independent_native=certificates)))
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=ROOT/'artifacts/ffgd/v2/datasets')
    parser.add_argument('--output', type=Path, default=ROOT/'artifacts/ffgd/v2/logs/v2_same_endpoint_path_diagnostic.json')
    options = parser.parse_args()
    print(run(options.dataset, options.output))
