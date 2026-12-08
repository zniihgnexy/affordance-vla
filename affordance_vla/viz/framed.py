"""Cameras that know which coordinate frame they are posed in, so points of another frame are not projected by mistake.

Two frames meet in this bundle and they differ by 0.7 m in z: the S2-1 scene frame (the heads' labels and cameras)
and the robot base frame of AFFO-20 / S1-2 (the Q7 snapshots: gripper, contact, action chunks).
`FramedCameras.project` raises if the frame of the points is not the frame of the cameras.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from affordance_vla.affordance.lift import project
from affordance_vla.affordance.schema import Camera

S2_1_FRAME = "s2_1_scene"  # the frame of the S2-1 labels, cameras and the 3D figures
Q7_FRAME = "rc365_base"  # robot base frame of AFFO-20 / S1-2: Q7 gripper, contacts, chunks, `cameras_base.json`
MUJOCO_TO_OPENCV = np.diag(
    [1.0, -1.0, -1.0]
)  # MuJoCo cameras look along -z with y up; the module's look along +z, y down


@dataclass(frozen=True)
class FramedCameras:
    frame: str
    cameras: tuple[Camera, ...]

    def project(self, view: int, points: np.ndarray, points_frame: str) -> tuple[np.ndarray, np.ndarray]:
        """Pixels (N, 2) and depth (N,) of `points` (N, 3) given in `points_frame` seen by camera `view`."""
        if points_frame != self.frame:
            raise ValueError(f"points are in frame {points_frame!r} but the cameras are posed in {self.frame!r}")
        return project(self.cameras[view], points)

    @classmethod
    def from_mujoco(cls, frame: str, specs: dict, size: int = 224) -> FramedCameras:
        """Cameras from a `cameras_base.json` dict {name: {pos, rot, focal, size}} (MuJoCo convention), at `size` px."""
        cams = []
        for name in sorted(specs):  # robot0_agentview_left, robot0_agentview_right
            s = specs[name]
            f = float(s["focal"]) * size / float(s["size"])
            T = np.eye(4)
            T[:3, :3] = np.asarray(s["rot"], float) @ MUJOCO_TO_OPENCV
            T[:3, 3] = np.asarray(s["pos"], float)
            cams.append(Camera(name, np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1.0]]), T, (size, size)))
        return cls(frame, tuple(cams))
