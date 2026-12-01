"""Freeze public paper-test inputs and privately certify synthetic witnesses."""
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import torch

from ffgd.api import boundary_codec, task_codec
from ffgd.contracts import Candidate, PoseConstraint, SceneSpec, SphereObstacle, TaskSpec
from ffgd.data import _joint_pair_control, _prior_shape_failure, _quintic_step, _screen_joint_pair
from ffgd.geometry import Geometry
from ffgd.physics import DifferentiableTree
from ffgd.problem_io import load_problem
from ffgd.propagation import Propagator
from ffgd.robot import Robot
from ffgd.temporal import pose_errors
from ffgd.trajectory import knots
from ffgd.validation import validate
from ffgd_verify_multimodal import read_json, sha256, write_json


TIP_OFFSET = np.array([.0475, 0., 0.])


def start_snapshot(robot, start):
    data = robot.new_data()
    data.qpos[robot.qpos_ids] = robot.B @ start
    mujoco.mj_forward(robot.model, data)
    return robot.snapshot(data)


def world_targets(robot, data, duration, profile):
    poses = []
    for tip, body in enumerate(robot.tips):
        rotation = data.xmat[body].reshape(3, 3)
        position = data.xpos[body]
        if tip == 0:
            position = position + rotation @ TIP_OFFSET
        poses.append(PoseConstraint(duration, tip, position, rotation, profile['position_m'], profile['rotation_rad']))
    return tuple(poses)


def fixed_base_hint(robot, start, poses, resolution):
    """Uses the initial base pose and public terminal targets without a path."""
    data = robot.new_data()
    lower = robot.lower + 1e-6
    upper = robot.upper - 1e-6

    def residual(q):
        data.qpos[robot.qpos_ids] = robot.B @ q
        mujoco.mj_kinematics(robot.model, data)
        values = []
        for target in poses:
            body = robot.tips[target.tip]
            rotation = data.xmat[body].reshape(3, 3)
            position = data.xpos[body]
            if target.tip == 0:
                position = position + rotation @ TIP_OFFSET
            values.extend((position - target.position) / target.position_tolerance)
            values.extend(Rotation.from_matrix(target.rotation.T @ rotation).as_rotvec() / target.rotation_tolerance)
        return np.r_[values, .08 * (q - start) / .4]

    result = least_squares(residual, np.clip(start, lower, upper), bounds=(lower, upper), max_nfev=90,
                           ftol=1e-7, xtol=1e-7, gtol=1e-7)
    hint = np.clip(np.round(result.x / resolution) * resolution, robot.lower, robot.upper)
    errors = residual(hint)[:12].reshape(2, 2, 3)
    return hint, float(np.linalg.norm(errors[:, 0], axis=1).max()), float(np.linalg.norm(errors[:, 1], axis=1).max())


class SphereProbe:
    """Screen sphere proposals with native geometry on stored path states."""

    def __init__(self, radius):
        self.robot = Robot(scene=SceneSpec(spheres=(SphereObstacle([0., 0., 0.], radius),)))
        self.model = self.robot.model
        self.data = mujoco.MjData(self.model)
        self.sphere = self.model.geom('ffgd_obstacle_geom_0').id
        geometry = Geometry(self.robot)
        pairs = geometry.ids[geometry.pairs]
        self.geoms = pairs[np.any(pairs == self.sphere, axis=1)]
        self.geoms = self.geoms[self.geoms != self.sphere]
        self.radii = self.model.geom_rbound[self.geoms] + radius
        # The terminal arm geometries provide reproducible proposal locations.
        terminals = [self.model.geom_bodyid[self.geoms] == body for body in self.robot.tips]
        self.anchors = np.flatnonzero(np.any(terminals, axis=0))
        if not len(self.anchors):
            raise ValueError('No arm tips available for synthetic obstacle placement')

    def path(self, states):
        positions, rotations = [], []
        for state in states:
            self.data.qpos[:] = state
            mujoco.mj_kinematics(self.model, self.data)
            positions.append(self.data.geom_xpos[self.geoms].copy())
            rotations.append(self.data.geom_xmat[self.geoms].copy())
        return np.array(positions), np.array(rotations)

    def clearance(self, path, center):
        positions, rotations = path
        lower = np.linalg.norm(positions - center, axis=-1) - self.radii
        self.data.geom_xpos[self.sphere] = center
        best = 10.
        for entry in np.argsort(lower, axis=None):
            time, column = np.unravel_index(entry, lower.shape)
            if lower[time, column] > best:
                break
            geom = self.geoms[column]
            self.data.geom_xpos[geom] = positions[time, column]
            self.data.geom_xmat[geom] = rotations[time, column]
            best = min(best, mujoco.mj_geomDistance(self.model, self.data, int(geom), self.sphere, 10., None))
        return float(best)

    def propose(self, witness, direct, tight, detour, rng, protocol):
        positions, _ = witness
        endpoints = tuple(values[[0, -1]] for values in witness)
        for _ in range(12):
            time = int(rng.integers(len(positions) // 4, 3 * len(positions) // 4))
            index = int(rng.choice(self.anchors))
            inner = positions[time, index].copy()
            if detour and tight:
                outer = direct[0][time, index].copy()
            else:
                direction = rng.normal(size=3)
                outer = inner + (.27 if tight else .55) * direction / np.linalg.norm(direction)
            if not tight:
                clearance = self.clearance(witness, outer)
                if clearance >= protocol['roomy_sampled_external_clearance_m']:
                    return outer, clearance, None
                continue
            # Approach the witness independently of the methods under test.
            target_gap = float(rng.uniform(.0036, .0048))
            if self.clearance(witness, outer) < target_gap:
                continue
            for _ in range(17):
                midpoint = (inner + outer) / 2
                if self.clearance(witness, midpoint) >= target_gap:
                    outer = midpoint
                else:
                    inner = midpoint
            if self.clearance(endpoints, outer) < protocol['minimum_scene_endpoint_clearance_m']:
                continue
            direct_gap = self.clearance(direct, outer)
            if detour and direct_gap > protocol['nonstraight_tight_direct_clearance_m']:
                continue
            return outer, self.clearance(witness, outer), direct_gap
        return None


def path_states(prop, codec, control, grid):
    return prop.native_rollout(codec, codec.encode(control), len(grid) - 1, grid)[0]


def propose(protocol, stratum, duration, detour, resolution, robot, tree, geometry, probe, rng, prior):
    margin = .035
    lower, upper = robot.lower + margin, robot.upper - margin
    start = np.clip(robot.spec.planner_zero + rng.uniform(-protocol['initial_variation_rad'], protocol['initial_variation_rad'], 17),
                    lower, upper)
    separation = float(np.max(abs(prior - start), axis=1).min())
    if separation < protocol['minimum_initial_separation_rad']:
        return None, 'START_NEAR_EXISTING_FAMILY'
    excursion = rng.uniform(*protocol['goal_excursion_rad'])
    goal = rng.uniform(np.maximum(lower, start - excursion), np.minimum(upper, start + excursion))
    if np.max(abs(goal - start)) < .24:
        return None, 'SMALL_JOINT_EXCURSION'
    n = 24
    initial = start_snapshot(robot, start)
    codec = boundary_codec(robot, initial, duration, n, origin='initial_position',
                           parameter_basis=protocol['parameter_basis'])
    prop = Propagator(tree, initial)
    direct = _joint_pair_control(start, goal, n)
    witness = direct
    if detour:
        phase = float(rng.uniform(.38, .62))
        center = start + _quintic_step(phase) * (goal - start)
        perturbation = rng.uniform(-1., 1., 17) * rng.uniform(*protocol['midpoint_amplitude_rad'])
        witness = _joint_pair_control(start, goal, n, (phase, center + perturbation))
    shape = _prior_shape_failure(robot, codec, witness)
    if shape is not None:
        return None, shape
    dense = np.unique(np.r_[np.linspace(0., duration, 97), knots(n) * duration])
    profile = protocol['numerical_profile']
    failure, terminal, _, _ = _screen_joint_pair(robot, geometry, prop, codec, witness, dense, .006)
    if failure is not None:
        return None, 'OPEN_WITNESS_' + failure
    poses = world_targets(robot, terminal, duration, profile)
    states = path_states(prop, codec, witness, dense)
    reference = path_states(prop, codec, direct, dense) if detour else states
    scratch = mujoco.MjData(robot.model)
    scratch.qpos[:] = reference[-1]
    mujoco.mj_kinematics(robot.model, scratch)
    direct_error = max(pose_errors(robot, scratch, pose)[0] for pose in poses)
    if detour and not stratum['tight'] and direct_error < protocol['nonstraight_roomy_direct_error_m']:
        return None, 'DIRECT_WORLD_ERROR_TOO_SMALL'
    witness_geoms = probe.path(states)
    direct_geoms = probe.path(reference) if detour else witness_geoms
    scene = probe.propose(witness_geoms, direct_geoms, stratum['tight'], detour, rng, protocol)
    if scene is None:
        return None, 'NO_SCENE_WITH_REQUIRED_CLEARANCE'
    center, external_gap, direct_gap = scene
    hint, hint_pos_ratio, hint_rot_ratio = fixed_base_hint(robot, start, poses, resolution)
    return dict(start=start, poses=poses, hint=hint, center=center, control=witness, direct_control=direct,
                hint_position_tolerance_ratio=hint_pos_ratio, hint_rotation_tolerance_ratio=hint_rot_ratio,
                sampled_external_gap_m=external_gap, direct_sampled_external_gap_m=direct_gap,
                direct_terminal_position_error_m=direct_error, nearest_start_infinity_norm_rad=separation), None


def certify(proposal, protocol, stratum, duration, attempt):
    robot = Robot(scene=SceneSpec(spheres=(SphereObstacle(proposal['center'], protocol['sphere_radius_m']),)))
    initial = start_snapshot(robot, proposal['start'])
    task = TaskSpec(duration, proposal['poses'], nominal_joint_goal=proposal['hint'])
    codec = task_codec(robot, initial, task, 24, origin='joint_endpoints', parameter_basis=protocol['parameter_basis'])
    prop = Propagator(DifferentiableTree(robot), initial)
    geometry = Geometry(robot)
    candidate = Candidate(proposal['control'], duration, attempt)
    report = validate(candidate, initial, task, prop, codec, geometry, protocol['numerical_profile'])
    if report['status'] != 'PLAN_VALID':
        return None, 'WITNESS_' + '_'.join(report.get('failures', [report['status']]))
    if stratum['tight']:
        low, high = protocol['tight_witness_clearance_m']
        sphere = robot.model.geom('ffgd_obstacle_geom_0').id
        if not low <= report['minimum_clearance'] <= high or sphere not in report['minimum_geometry_location']['pair']:
            return None, 'WITNESS_OUTSIDE_TIGHT_CLEARANCE_BAND'
    return (robot, initial, task, report), None


def publish(directory, private, task_id, stratum, duration, resolution, detour, attempt, proposal, certified, protocol):
    robot, snapshot, task, report = certified
    public = directory / 'tasks' / task_id
    hidden = private / task_id
    public.mkdir(parents=True)
    hidden.mkdir(parents=True)
    poses = [dict(asdict(pose), position=pose.position.tolist(), rotation=pose.rotation.tolist()) for pose in task.poses]
    problem = dict(schema='ffgd_public_problem_v1', id=task_id, split='TEST', initial={'snapshot_file': 'initial_state.npz'},
                   task=dict(duration=duration, poses=poses, nominal_joint_goal=task.nominal_joint_goal.tolist(),
                             terminal_policy=task.terminal_policy),
                   scene=dict(spheres=[dict(center=proposal['center'].tolist(), radius=protocol['sphere_radius_m'])]))
    write_json(public / 'problem.json', problem)
    np.savez_compressed(public / 'initial_state.npz', state=snapshot.state, mask=snapshot.mask, model_hash=snapshot.model_hash)
    _, restored, reconstructed, _ = load_problem(public / 'problem.json')
    assert np.array_equal(restored.state, snapshot.state) and restored.model_hash == robot.model_hash
    assert np.array_equal(reconstructed.nominal_joint_goal, task.nominal_joint_goal)
    np.savez_compressed(hidden / 'witness.npz', control=proposal['control'], straight_control=proposal['direct_control'],
                        duration=duration, seed=attempt)
    write_json(hidden / 'witness_validation.json', report)
    return dict(id=task_id, path=(public / 'problem.json').relative_to(directory).as_posix(),
                sha256=sha256(public / 'problem.json'), initial_state_sha256=sha256(public / 'initial_state.npz'),
                stratum=stratum['name'], nonstraight=detour, duration_seconds=duration, attempt=attempt,
                hint_resolution_rad=resolution, scene_hash=robot.scene.identity, robot_physical_hash=robot.physical_hash,
                witness_validation_sha256=sha256(hidden / 'witness_validation.json'),
                witness_sha256=sha256(hidden / 'witness.npz'),
                witness_clearance_m=report['minimum_clearance'],
                witness_velocity_ratio=report['max_reference_velocity_ratio'],
                witness_acceleration_ratio=report['max_reference_acceleration_ratio'],
                **{key: value for key, value in proposal.items() if key.endswith(('_m', '_ratio', '_rad'))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--private-witnesses', type=Path, required=True)
    args = parser.parse_args()
    config = read_json(args.config)
    protocol = dict(config, numerical_profile=read_json(ROOT / config['profile']))
    output, private = args.output.resolve(), args.private_witnesses.resolve()
    if output == private or output in private.parents or private in output.parents:
        raise ValueError('Public artifacts and private witness files require separate directories')
    output.mkdir(parents=True, exist_ok=False)
    private.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    names = ('prior_families', 'development_families')
    prior = []
    prior_sources = {}
    for name in names:
        entries = [read_json(path) for path in sorted((ROOT / config[name]).glob('*/family.json'))]
        if not entries or not any(entry['complete'] for entry in entries):
            raise ValueError('Missing existing family records for isolation: ' + name)
        selected = [entry['requested_start'] for entry in entries if entry['complete']]
        prior.extend(selected)
        prior_sources[name] = len(selected)
    prior = np.asarray(prior)
    write_json(output / 'generator_inputs.json', dict(config=config, config_sha256=sha256(args.config),
        profile_sha256=sha256(ROOT / config['profile']), generator_sha256=sha256(Path(__file__)),
        existing_complete_family_counts=prior_sources))
    robot = Robot()
    tree, geometry = DifferentiableTree(robot), Geometry(robot)
    probe = SphereProbe(config['sphere_radius_m'])
    rows, ledger = [], []
    for slot in range(config['tasks_per_stratum']):
        detour = slot in config['nonstraight_slots']
        resolution = config['near_hint_resolution_rad'] if slot < 3 else config['coarse_hint_resolution_rad']
        for layer, stratum in enumerate(config['strata']):
            task_id = f'paper24_{stratum["name"]}_{slot+1:02d}'
            durations = stratum['durations_seconds']
            duration = float(durations[(slot + layer) % len(durations)])
            for attempt in range(config['max_attempts_per_slot']):
                rng = np.random.default_rng(np.random.SeedSequence([config['seed'], layer, slot, attempt]))
                accepted, reason = propose(protocol, stratum, duration, detour, resolution, robot, tree, geometry, probe, rng, prior)
                if accepted is not None:
                    certified, reason = certify(accepted, protocol, stratum, duration, attempt)
                ledger.append(dict(id=task_id, attempt=attempt, reason=reason))
                write_json(output / 'generation_ledger.json', ledger)
                if reason is None:
                    row = publish(output, private, task_id, stratum, duration, resolution, detour, attempt, accepted, certified, protocol)
                    rows.append(row)
                    prior = np.vstack((prior, accepted['start']))
                    print(f'{len(rows):02d} {task_id} accepted after {attempt+1} attempts', flush=True)
                    break
            else:
                raise RuntimeError('Frozen generation contract exhausted for ' + task_id)
    count = Counter(row['stratum'] for row in rows)
    if len(rows) != 24 or len({row['scene_hash'] for row in rows}) != 24 or any(value != 6 for value in count.values()):
        raise RuntimeError('Wrong frozen test denominator or duplicate geometry')
    write_json(output / 'holdout_manifest.json', dict(
        schema=protocol['schema'], passed=True, source_kind='FROZEN_TEST24', split='TEST', seed=config['seed'],
        config_sha256=sha256(args.config), generator_sha256=sha256(Path(__file__)),
        ledger_sha256=sha256(output / 'generation_ledger.json'), candidate_seeds=config['seeds'],
        admission=dict(strata=dict(count), nonstraight=sum(row['nonstraight'] for row in rows),
                       attempts=len(ledger), rejection_counts=dict(Counter(row['reason'] for row in ledger if row['reason']))),
        problems=rows))


if __name__ == '__main__':
    main()
