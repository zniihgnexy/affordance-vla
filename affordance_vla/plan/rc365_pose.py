"""The gripper's pose at a first event against the plan's 3D content (AFFO-59, S3-1). Only numpy.

Two numbers per event, both angles in degrees: how far the direction the gripper was moving over the last
`APPROACH_STEPS` steps (the plan's `approach` is defined the same way, `rc365_plan.approach_direction`) is from the
plan's approach direction, and how far the closing line of the fingers is from the plan's closing line. The closing
line is the y axis of the end-effector rotation the simulator reports relative to the base
(`state.end_effector_rotation_relative`, quaternion x y z w): on the target demonstrations it equals the plan's
own closing label to 0.0 degrees
(`tests/rc365/test_rc365_pose.py` pins the convention, the check is in the S3-1 record).
"""
from __future__ import annotations

import numpy as np

from affordance_vla.plan.rc365_plan import approach_direction, canonical_line, quat_to_mat

CLOSING_AXIS = 1  # column of the relative end-effector rotation matrix that is the fingers' closing line


def line_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Angle between two undirected lines, 0 to 90 degrees."""
    return float(np.degrees(np.arccos(min(1.0, abs(float(np.asarray(a) @ np.asarray(b)))))))


def direction_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Angle between two directions (unit vectors), 0 to 180 degrees."""
    return float(np.degrees(np.arccos(np.clip(float(np.asarray(a) @ np.asarray(b)), -1.0, 1.0))))


def closing_line(quat_xyzw: np.ndarray) -> np.ndarray:
    return canonical_line(quat_to_mat(np.asarray(quat_xyzw, dtype=float))[:, CLOSING_AXIS])


def event_pose(positions: np.ndarray, quat_xyzw: np.ndarray, plan_approach: np.ndarray,
               plan_closing: np.ndarray) -> dict:
    """Pose record at an event. `positions` (n, 3): the gripper (base frame) at the last steps, the event step last."""
    positions = np.asarray(positions, dtype=float)
    moved = approach_direction(positions, len(positions) - 1)
    line = closing_line(quat_xyzw)
    return {"approach_motion": np.round(moved, 4).tolist(), "closing_line": np.round(line, 4).tolist(),
            "approach_err_deg": direction_angle_deg(moved, plan_approach) if np.linalg.norm(moved) else None,
            "closing_err_deg": line_angle_deg(line, canonical_line(plan_closing))}
