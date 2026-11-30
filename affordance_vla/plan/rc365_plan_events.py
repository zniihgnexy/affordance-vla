"""Plan events of one replayed RoboCasa365 demonstration (AFFO-20): the extraction record plus the lerobot state.

The extraction (`scripts/data/rc365_extract.py`, world frame) says at which step the gripper first took hold of the
object or touched the part; the lerobot `observation.state` of the same episode gives, per step, the robot base pose
(0:3 position, 3:7 quaternion xyzw) and the gripper position relative to the base (7:10). The plan is expressed in
that base frame (`rc365_plan.py`); the world vectors of the record are rotated into it by `R_base^T` at the event step
(checked: `R^T (ee_world - base) = ee_rel` to 1 mm). Only numpy is used.
"""
from __future__ import annotations

import numpy as np

from affordance_vla.plan.rc365_plan import PlanEvent, approach_direction, canonical_line, quat_to_mat, unit

MIN_LIFT_M = 0.03  # an object grasp counts as a pick when the object rises this much while held (as AFFO-15)
SIGN_THRESHOLD = 1e-3  # joint change (rad or m) below which the part did not move: no motion label
MIN_LEVER_M = 0.01  # a hinge contact closer than this to its axis has no stable tangent direction
SLIDE, HINGE = 2, 3  # mjtJoint codes stored by the extraction


def _mat(values) -> np.ndarray:
    return np.asarray(values, dtype=float).reshape(3, 3)


def pick_event(result: dict) -> dict | None:
    """The first held grasp that lifted the object, or the (single) part touch; None when the episode has neither."""
    for event in result["events"]:
        if event["kind"] == "part" or event.get("lift_m", 0.0) >= MIN_LIFT_M:
            return event
    return None


def part_motion_vectors(joint_type: int, sign: float, axis: np.ndarray, anchor: np.ndarray, contact_world: np.ndarray,
                        to_base: np.ndarray) -> tuple[str, np.ndarray, np.ndarray]:
    """(kind, motion, turn) in the base frame of a part touch: `sign` (+1 / -1, 0 = unknown) times the joint axis
    (slide: the direction of travel; hinge: the tangent at the contact, and the turn axis)."""
    axis = unit(np.asarray(axis, dtype=float))
    if joint_type == SLIDE:
        return "slide", to_base @ (sign * axis), np.zeros(3)
    lever = np.asarray(contact_world, dtype=float) - np.asarray(anchor, dtype=float)
    lever = lever - (lever @ axis) * axis
    motion = sign * unit(np.cross(axis, lever)) if sign and np.linalg.norm(lever) >= MIN_LEVER_M else np.zeros(3)
    return "hinge", to_base @ motion, to_base @ (sign * axis)


def _part_motion(event: dict, contact_world: np.ndarray, to_base: np.ndarray) -> tuple[str, np.ndarray, np.ndarray]:
    """(kind, motion, turn) of a part touch from the joint it drives; the sign is read to the demonstration end."""
    if event.get("joint_type") is None:
        return "hinge", np.zeros(3), np.zeros(3)
    change = event["q_end"] - event["q_start"]
    sign = float(np.sign(change)) if abs(change) > SIGN_THRESHOLD else 0.0
    return part_motion_vectors(event["joint_type"], sign, event["joint_axis"], event["joint_anchor"], contact_world,
                               to_base)


def event_from_result(result: dict, state: np.ndarray) -> tuple[PlanEvent, int] | None:
    """(plan event in the base frame, its step) of an episode, or None if it has no usable event.

    `state` is the (T, 16) `observation.state` of the same episode.
    """
    found = pick_event(result)
    step = None if found is None else int(found["step"])
    if found is None or len(state) != result["steps"] or not 0 <= step < len(state):
        return None
    to_base = quat_to_mat(state[step, 3:7]).T
    rel = state[:, 7:10]
    closing = canonical_line(to_base @ _mat(found["ee_rot"])[:, 0])
    approach = approach_direction(rel, step)
    if found["kind"] == "object":
        kind, motion, turn = "grasp", np.zeros(3), np.zeros(3)
    else:
        points = np.array(found["points"]) if found["points"] else np.asarray(found["grasp_centre"])[None]
        kind, motion, turn = _part_motion(found, points.mean(axis=0), to_base)
    return PlanEvent(kind, rel[step].copy(), approach, closing, motion, turn), step
