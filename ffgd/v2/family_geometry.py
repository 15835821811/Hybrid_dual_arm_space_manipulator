"""Native obstacle placement on witnessed world paths for synthetic tasks."""
import mujoco
import numpy as np

from ..contracts import BoxObstacle, SceneSpec, SphereObstacle
from ..geometry import Geometry
from ..robot import Robot


def scene_with_obstacle(kind, center):
    if kind == 'sphere':
        return SceneSpec(spheres=(SphereObstacle(center, .04),))
    if kind == 'box':
        return SceneSpec(boxes=(BoxObstacle(center, [.034, .026, .046], np.eye(3)),))
    raise ValueError(f'Unknown obstacle type: {kind}')


class ObstaclePlacement:
    def __init__(self, kind):
        robot = Robot(scene=scene_with_obstacle(kind, np.zeros(3)))
        self.model = model = robot.model
        self.data = mujoco.MjData(model)
        self.obstacle = model.geom('ffgd_obstacle_geom_0').id
        geometry = Geometry(robot)
        pairs = geometry.ids[geometry.pairs]
        obstacle_pairs = pairs[np.any(pairs == self.obstacle, axis=1)]
        self.geoms = obstacle_pairs[obstacle_pairs != self.obstacle]
        self.radii = model.geom_rbound[self.geoms] + model.geom_rbound[self.obstacle]
        self.anchors = np.flatnonzero(np.isin(model.geom_bodyid[self.geoms], robot.tips))
        mujoco.mj_forward(model, self.data)

    def sample_path(self, qpos):
        centers, rotations = [], []
        for state in qpos:
            self.data.qpos[:] = state
            mujoco.mj_kinematics(self.model, self.data)
            centers.append(self.data.geom_xpos[self.geoms].copy())
            rotations.append(self.data.geom_xmat[self.geoms].copy())
        return np.asarray(centers), np.asarray(rotations)

    def clearance(self, trace, position):
        centers, rotations = trace
        lower = np.linalg.norm(centers-position, axis=-1) - self.radii
        self.data.geom_xpos[self.obstacle] = position
        closest = 10.
        for flat in np.argsort(lower, axis=None):
            time, index = np.unravel_index(flat, lower.shape)
            if lower[time, index] > closest:
                break
            geom = self.geoms[index]
            self.data.geom_xpos[geom], self.data.geom_xmat[geom] = centers[time, index], rotations[time, index]
            distance = mujoco.mj_geomDistance(self.model, self.data, int(geom), self.obstacle, 10., None)
            closest = min(closest, distance)
        return float(closest)

    def choose(self, witnessed, straight, rng, *, tight, detour):
        witness = self.sample_path(witnessed)
        direct = self.sample_path(straight) if detour else witness
        endpoints = tuple(array[[0, -1]] for array in witness)
        count = len(witnessed)
        for _ in range(18):
            time = rng.integers(count//4, 3*count//4)
            geom = int(rng.choice(self.anchors))
            inner = witness[0][time, geom].copy()
            direction = rng.normal(size=3)
            offset = (.26 if tight else .65) * direction / np.linalg.norm(direction)
            outer = direct[0][time, geom].copy() if tight and detour else inner + offset
            if not tight:
                gap = self.clearance(witness, outer)
                if gap >= .045:
                    return dict(center=outer, reference_clearance_m=gap, direct_clearance_m=self.clearance(direct, outer))
                continue
            target = rng.uniform(.004, .008)
            if self.clearance(witness, outer) < target:
                continue
            for _ in range(14):
                middle = (inner+outer)/2.
                if self.clearance(witness, middle) < target:
                    inner = middle
                else:
                    outer = middle
            direct_gap = self.clearance(direct, outer)
            if self.clearance(endpoints, outer) < .015 or (detour and direct_gap >= -.004):
                continue
            return dict(center=outer, reference_clearance_m=self.clearance(witness, outer), direct_clearance_m=direct_gap)
        return None
