"""Fixed-size feature vectors of the interaction descriptor, the plan-only controls, and the labels (AFFO-32).

`block_features` turns the arrays of one stored moment (rc365_interaction.py, rc365_interaction_io.py) into named
blocks, one per descriptor part S1..S4; `motion_features` gives S5 from the event's tracks. A block is a float32
vector; the retrieval and prediction checks (affordance_vla/analysis/interaction_checks.py) weigh the blocks by
1 / sqrt(length), so every part counts the same however many numbers it has.

The plan-only controls hold what the current plan gives (Pipeline v4: contact point, approach direction, closing line,
where the gripper moves next) and nothing about the geometry around the gripper.

Frames. The descriptor of a moment is in that moment's gripper frame (x closing line, z approach). The labels the
nearest-neighbour checks compare (closing line, post-contact motion) are in the target's frame: the part body's frame
for a part, the handle-aligned category frame for a mug (rc365_symmetry), as the labels of AFFO-15 and AFFO-18.
Only numpy is used.
"""

from __future__ import annotations

import numpy as np

from affordance_vla.plan import rc365_interaction as ia
from affordance_vla.plan.rc365_interaction_io import OFFSETS

MOTION_WINDOW = 20  # steps: the post-contact motion is the gripper's displacement over this many steps (1 s)
MIN_MOTION_M = 0.02  # below this displacement the motion direction is unset (as AFFO-15)
MOTION_SCALE_M = 0.10  # displacements are divided by this in the features
FORCE_SCALE_N = 50.0
BLOCKS = ("s1", "s2", "s3", "s4", "s5")


def _unit(v: np.ndarray) -> np.ndarray | None:
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else None


def _outer(axis: np.ndarray) -> np.ndarray:
    """The six distinct entries of a (sign-free) axis's outer product."""
    return np.outer(axis, axis)[np.triu_indices(3)]


def moment_of(event: dict, k: int) -> dict:
    """The arrays of moment k with the `m<k>_` prefix removed, as float32 / bool arrays ready for the geometry code."""
    prefix = f"m{k}_"
    out = {key[len(prefix) :]: event[key] for key in event if key.startswith(prefix)}
    for key in ("points", "normals", "finger_dist", "grip_points"):
        out[key] = out[key].astype(np.float32)
    return out


def block_features(event: dict, k: int, radius: float, cells: int) -> dict[str, np.ndarray]:
    """S1..S4 of moment k at sphere radius `radius` (S1 and S2 cut to it)."""
    m = ia.crop(moment_of(event, k), radius)
    s1 = ia.distance_fields(m["points"], m["is_target"], radius, cells).ravel()
    iface, vec = m["iface_points"] / radius, m["iface_to_target"] / radius
    if len(iface):
        s2 = np.concatenate(
            [
                [len(iface) / ia.IFACE_MAX_POINTS],
                iface.mean(0),
                vec.mean(0),
                iface.std(0),
                [np.linalg.norm(vec, axis=1).mean()],
            ]
        )
    else:
        s2 = np.zeros(11)
    s3 = np.concatenate([m["clearance"] / ia.CLEARANCE_CAP_M, [m["clearance"].min() / ia.CLEARANCE_CAP_M]])
    contact = m["contact_pos"]
    if len(contact):
        counts = np.bincount(m["contact_finger"], minlength=2) / 4.0
        s4 = np.concatenate(
            [counts, contact.mean(0) / radius, m["contact_normal"].mean(0), [m["contact_force"].sum() / FORCE_SCALE_N]]
        )
    else:
        s4 = np.zeros(9)
    return {
        "s1": s1.astype(np.float32),
        "s2": s2.astype(np.float32),
        "s3": s3.astype(np.float32),
        "s4": s4.astype(np.float32),
    }


def track_index(event: dict, meta: dict, offset: int) -> int | None:
    """Index into the event's `track_*` arrays of the step t0 + offset, or None when the episode has no such step."""
    hit = np.flatnonzero(event["track_step"] == meta["step"] + offset)
    return int(hit[0]) if len(hit) else None


def displacement(event: dict, meta: dict, start: int, stop: int, frame: int) -> np.ndarray | None:
    """Gripper-centre displacement from step t0 + start to t0 + stop, in the gripper frame of step t0 + frame."""
    i, j, f = (track_index(event, meta, o) for o in (start, stop, frame))
    if None in (i, j, f):
        return None
    return (event["track_centre"][j] - event["track_centre"][i]) @ event["track_rot"][f]


def motion_features(event: dict, meta: dict, k: int, forward: bool) -> np.ndarray:
    """S5 of moment k, 14 numbers (zeros for what the episode does not have):
    backward displacement over 10 steps before the moment (3, gripper frame of the moment), forward displacement over
    the next 20 steps (3, only when `forward`), the joint axis as outer product (6, parts only; sign free), the joint's
    change over the next 20 steps divided by its range (1) and its sign (1) (both only when `forward`)."""
    offset = OFFSETS[k]
    out = np.zeros(14, dtype=np.float32)
    back = displacement(event, meta, offset - 10, offset, offset)
    if back is not None:
        out[0:3] = back / MOTION_SCALE_M
    if forward:
        fwd = displacement(event, meta, offset, offset + MOTION_WINDOW, offset)
        if fwd is not None:
            out[3:6] = fwd / MOTION_SCALE_M
    if "track_axis" in event:
        i = track_index(event, meta, offset)
        if i is not None:
            out[6:12] = _outer(event["track_axis"][i] @ event["track_rot"][i])
        if forward:
            j = track_index(event, meta, offset + MOTION_WINDOW)
            if i is not None and j is not None:
                dq = float(event["track_q"][j] - event["track_q"][i])
                span = abs(meta["joint_range"][1] - meta["joint_range"][0]) or 1.0
                out[12], out[13] = dq / span, float(np.sign(dq)) if abs(dq) > 1e-3 else 0.0
    return out


def contact_point_world(event: dict, k: int) -> np.ndarray:
    """The contact point of moment k in the world: the mean finger-target contact, else the target surface point
    nearest to the fingertip middle."""
    m = moment_of(event, k)
    origin, rot = m["origin_world"], m["rot_world"]
    if len(m["contact_pos"]):
        local = m["contact_pos"].mean(axis=0)
    else:
        target = m["points"][m["is_target"]]
        local = target[np.linalg.norm(target, axis=1).argmin()] if len(target) else np.zeros(3)
    return origin + rot @ local


def plan_features(event: dict, meta: dict, frame: str) -> np.ndarray:
    """The plan-only control at t0: contact point (3), approach (3), closing line (6, outer product), post-contact
    motion direction (3, zeros when the gripper hardly moves), in the robot base frame (`frame='base'`) or the
    target's own frame (`'target'`: the part body or the object body; arbitrary azimuth for a mug)."""
    i = track_index(event, meta, 0)
    rot = event["track_rot"][i]
    if frame == "base":
        origin, axes = event["track_base_pos"][i], event["track_base_rot"][i]
    else:
        origin, axes = event["track_target_pos"][i], event["track_target_rot"][i]
    point = (contact_point_world(event, 2) - origin) @ axes
    approach, closing = rot[:, 2] @ axes, rot[:, 0] @ axes
    move = displacement(event, meta, 0, MOTION_WINDOW, 0)
    direction = np.zeros(3)
    if move is not None and np.linalg.norm(move) >= MIN_MOTION_M:
        direction = (rot @ move) @ axes / np.linalg.norm(move)
    return np.concatenate([point, approach, _outer(closing), direction]).astype(np.float32)


def approach_plan_features(event: dict, meta: dict, k: int) -> np.ndarray:
    """The plan-only control for predicting from an approach moment k: where the contact will be (3, in the moment's
    gripper frame), that point in the robot base frame (3) and the approach direction in the base frame (3)."""
    m = moment_of(event, k)
    i = track_index(event, meta, OFFSETS[k])
    base_pos, base_rot = event["track_base_pos"][i], event["track_base_rot"][i]
    contact = contact_point_world(event, 2)
    local = (contact - m["origin_world"]) @ m["rot_world"]
    return np.concatenate(
        [local / MOTION_SCALE_M, (contact - base_pos) @ base_rot, m["rot_world"][:, 2] @ base_rot]
    ).astype(np.float32)


def prediction_targets(event: dict, meta: dict, k: int) -> dict:
    """What an approach moment k is asked to predict, in its gripper frame: the closing line at t0 (unit, sign-free
    line) and the direction the gripper moves over the next 20 steps after t0 (unit; None when it hardly moves)."""
    frame = moment_of(event, k)["rot_world"]
    rot0 = event["track_rot"][track_index(event, meta, 0)]
    closing = frame.T @ rot0[:, 0]
    move = displacement(event, meta, 0, MOTION_WINDOW, OFFSETS[k])
    direction = None if move is None or np.linalg.norm(move) < MIN_MOTION_M else move / np.linalg.norm(move)
    return {"closing": closing, "motion": direction}
