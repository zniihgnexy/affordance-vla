"""The gripper without the arm: the hand and the two fingers as collision geoms in the grasp frame (AFFO-45; CPU).

The geoms are the ones of the simulator's gripper (`gripper0_right_*`): the hand's collision mesh, each finger's
collision mesh and each finger's pad box. They are read from the model once, at the opening asked for, and kept as
poses in the GRASP FRAME: origin at the middle of the two fingertips, axes (columns) closing line, y, approach (the
frame of `rc365_sphere.SphereRig.frame`: the end-effector site's axes). Placing the proxy at a grasp frame in the world
then only needs the frame (`place`): the arm does not exist, so whether the arm can get there is not part of this
check.

The opening is the gap between the two pads (`mj_geomDistance` of the pad boxes), solved for by bisection on the
finger joints.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GRIPPER = "gripper0_right"
PARTS = ("finger1", "finger2", "palm")
SOLVE_ITERATIONS = 40


@dataclass
class Proxy:
    geoms: np.ndarray  # (n,) geom ids in the model
    part: np.ndarray  # (n,) index into PARTS
    pos: np.ndarray  # (n, 3) in the grasp frame
    rot: np.ndarray  # (n, 3, 3)
    gap: float  # the pad gap this pose was made for, metres
    reach: float  # radius around the grasp frame origin that contains every geom, metres

    def place(self, data, origin: np.ndarray, rot: np.ndarray) -> None:
        """Put the geoms of the proxy at the grasp frame (`origin`, `rot`) in the world: writes `geom_xpos` and
        `geom_xmat` of `data` (a kinematics-only copy; nothing else changes)."""
        data.geom_xpos[self.geoms] = origin + self.pos @ rot.T
        data.geom_xmat[self.geoms] = np.einsum("ij,njk->nik", rot, self.rot).reshape(-1, 9)


class ProxyBuilder:
    """Reads the gripper geoms of a model once; `at_gap(w)` gives the proxy for a pad gap."""

    def __init__(self, env):
        import mujoco

        self.mj = mujoco
        self.env = env
        self.model = env.sim.model._model
        self.rig_site = env.robots[0].eef_site_id["right"]
        names = [self.model.geom(g).name for g in range(self.model.ngeom)]

        def find(suffix):
            hits = [g for g, n in enumerate(names) if n == f"{GRIPPER}_{suffix}"]
            if len(hits) != 1:
                raise RuntimeError(f"expected one geom {GRIPPER}_{suffix}, found {len(hits)}")
            return hits[0]

        self.by_part = {
            "palm": [find("hand_collision")],
            "finger1": [find("finger1_collision"), find("finger1_pad_collision")],
            "finger2": [find("finger2_collision"), find("finger2_pad_collision")],
        }
        self.pads = (find("finger1_pad_collision"), find("finger2_pad_collision"))
        self.joints = [self.model.joint(f"{GRIPPER}_finger_joint{k}").qposadr[0] for k in (1, 2)]
        self.limits = [self.model.joint(f"{GRIPPER}_finger_joint{k}").range for k in (1, 2)]
        tips = [self.model.body(f"{GRIPPER}_finger_joint{k}_tip").id for k in (1, 2)]
        self.tips = tips
        self.qpos = np.array(env.sim.data._data.qpos)

    def _pose(self, offset: float):
        """MjData with the fingers `offset` away from closed, kinematics done."""
        d = self.mj.MjData(self.model)
        d.qpos[:] = self.qpos
        d.qpos[self.joints[0]] = np.clip(offset, *self.limits[0])
        d.qpos[self.joints[1]] = np.clip(-offset, *self.limits[1])
        self.mj.mj_kinematics(self.model, d)
        return d

    def gap_at(self, offset: float) -> float:
        d = self._pose(offset)
        out = np.zeros(6)
        return float(self.mj.mj_geomDistance(self.model, d, self.pads[0], self.pads[1], 1.0, out))

    @property
    def gap_range(self) -> tuple[float, float]:
        return self.gap_at(0.0), self.gap_at(self.limits[0][1])

    def at_gap(self, gap: float) -> Proxy:
        lo, hi = self.gap_range
        if not lo - 1e-6 <= gap <= hi + 1e-6:
            raise ValueError(f"pad gap {gap:.4f} m is outside the gripper's range {lo:.4f} to {hi:.4f} m")
        a, b = 0.0, float(self.limits[0][1])
        for _ in range(SOLVE_ITERATIONS):
            mid = (a + b) / 2
            a, b = (mid, b) if self.gap_at(mid) < gap else (a, mid)
        d = self._pose((a + b) / 2)
        origin = np.mean([d.xpos[t] for t in self.tips], axis=0)
        rot = d.site_xmat[self.rig_site].reshape(3, 3)
        geoms, part = [], []
        for i, name in enumerate(PARTS):
            for g in self.by_part[name]:
                geoms.append(g)
                part.append(i)
        geoms = np.array(geoms)
        pos = (d.geom_xpos[geoms] - origin) @ rot
        mats = np.einsum("ji,njk->nik", rot, d.geom_xmat[geoms].reshape(-1, 3, 3))
        reach = float(np.max(np.linalg.norm(pos, axis=1) + self.model.geom_rbound[geoms]))
        return Proxy(geoms, np.array(part), pos, mats, gap, reach)

    def frame_check(self) -> dict:
        """The grasp frame's axes against the fingers' geometry: the tip-to-tip direction and the direction from
        the hand to the fingertips, in the grasp frame (a check of the convention, see the module doc)."""
        d = self._pose(0.02)
        rot = d.site_xmat[self.rig_site].reshape(3, 3)
        tips = np.array([d.xpos[t] for t in self.tips])
        closing = (tips[0] - tips[1]) / np.linalg.norm(tips[0] - tips[1])
        hand = d.xpos[self.model.body(f"{GRIPPER}_right_gripper").id]
        approach = (tips.mean(axis=0) - hand) / np.linalg.norm(tips.mean(axis=0) - hand)
        return {"closing_in_frame": (rot.T @ closing).tolist(), "approach_in_frame": (rot.T @ approach).tolist()}
