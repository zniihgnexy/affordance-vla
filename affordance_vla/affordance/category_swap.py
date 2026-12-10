"""Another instance of the same category in the same scene: the grasp that carries over (AFFO-63, S4-1, round 2;
numpy + scipy, no simulator).

A demonstration grasped instance X (a mug, a drawer handle). The counterfactual puts instance Y of the same category
where X was and asks for the grasp Y's category label asks for. The demonstrated grasp keeps its place relative to
the label: with `F_X` = (closing line, approach, closing x approach) at X's label centre `p_X` and `F_Y`, `p_Y` the same
for Y (both in the world), the new grasp is

    W_new = T(p_Y) R T(-p_X) W_src,      R = F_Y F_X^T

(the closing line is undirected: the sign of Y's line that turns the grasp least is taken). The object-centric
retargeting of `category_cf.retarget` then runs with `obj_new(t) = obj_src(t) obj_src(close)^-1 obj_Y`: Y rides with
the same rigid motion as X (the lifted mug, the pulled part) from its own start pose `obj_Y`.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from affordance_vla.affordance import category_cf as cf


def frame_of(closing: np.ndarray, approach: np.ndarray, sign: float = 1.0) -> np.ndarray:
    """Columns (closing, approach orthogonal to it, their cross product); `sign` flips the undirected closing line."""
    c = sign * np.asarray(closing, float)
    c = c / np.linalg.norm(c)
    a = np.asarray(approach, float)
    a = a - (a @ c) * c
    a = a / np.linalg.norm(a)
    return np.stack([c, a, np.cross(c, a)], axis=1)


def label_transform(src: dict, dst: dict) -> np.ndarray:
    """(4, 4) world transform that takes the label frame of `src` to that of `dst`; each is a dict of world-frame
    `centre`, `closing`, `approach`. Of the two signs of the undirected closing line the smaller turn is used."""
    f_src = frame_of(src["closing"], src["approach"])
    best = None
    for sign in (1.0, -1.0):
        rot = frame_of(dst["closing"], dst["approach"], sign) @ f_src.T
        angle = float(np.linalg.norm(Rotation.from_matrix(rot).as_rotvec()))
        if best is None or angle < best[0]:
            best = (angle, rot)
    rot = best[1]
    out = np.eye(4)
    out[:3, :3] = rot
    out[:3, 3] = np.asarray(dst["centre"], float) - rot @ np.asarray(src["centre"], float)
    return out


def carried_grasp(grasp_src_world: np.ndarray, src: dict, dst: dict) -> np.ndarray:
    """The demonstrated grasp (world pose of the gripper at the closing step) moved with the label from X to Y."""
    return label_transform(src, dst) @ grasp_src_world


def moving_object(obj_src: np.ndarray, close: int, obj_new_start: np.ndarray) -> np.ndarray:
    """(T, 4, 4) world poses of instance Y along the demonstration: Y starts at `obj_new_start` (its pose when the
    gripper closes) and moves as the source object did from the closing step on (identity before it)."""
    to_start = cf.inv(obj_src[close])
    return np.asarray([o @ to_start @ obj_new_start for o in obj_src])


def retarget_swap(
    eef: np.ndarray,
    obj_src: np.ndarray,
    close: int,
    obj_new_start: np.ndarray,
    grasp_world: np.ndarray,
    release: int | None = None,
    keep_slip: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """(targets (T, 4, 4), grasp in Y's frame): the gripper path of the demonstration for the new instance.

    By default the new grasp rides rigidly with Y from the closing step on. With `keep_slip` the hand keeps how it
    moved relative to the mug in the demonstration (the mug turned or slid in the hand by cm and tens of degrees
    during the carry, and the demonstration succeeded with that): from closing to the release step the target is
    `obj_new(t) grasp_obj (obj_src(close)^-1 eef(close))^-1 (obj_src(t)^-1 eef(t))`; for the mug swapped for itself
    this is the source gripper path itself."""
    obj_new = moving_object(obj_src, close, obj_new_start)
    grasp_obj = cf.inv(obj_new_start) @ grasp_world
    if not keep_slip:
        return cf.retarget(eef, obj_new, close, grasp_obj, release=release), grasp_obj
    out = cf.retarget(eef, obj_new, close, grasp_obj)
    rel_close = cf.inv(obj_src[close]) @ eef[close]
    end = len(eef) if release is None else min(release, len(eef))
    for t in range(close, min(end + 1, len(eef))):
        out[t] = obj_new[t] @ grasp_obj @ cf.inv(rel_close) @ cf.inv(obj_src[t]) @ eef[t]
    if end < len(eef):
        after = out[end] @ cf.inv(eef[end])
        out[end:] = np.asarray([after @ e for e in eef[end:]])
    return out, grasp_obj


def rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def yaw_of(rot: np.ndarray) -> float:
    """Rotation about the vertical of a body that stands on its own z axis."""
    return float(np.arctan2(rot[1, 0], rot[0, 0]))


def place_on_floor(points_body: np.ndarray, yaw: float, centroid_xy: np.ndarray, bottom_z: float):
    """(rotation, position) of a z-up body with surface `points_body` turned by `yaw` about the vertical, whose
    horizontal centroid is at `centroid_xy` and whose lowest point is at height `bottom_z`."""
    rot = rot_z(yaw)
    p = points_body @ rot.T
    pos = np.array([*(np.asarray(centroid_xy, float) - p[:, :2].mean(0)), bottom_z - p[:, 2].min()])
    return rot, pos


def horizontal_angle(v: np.ndarray) -> float:
    return float(np.arctan2(v[1], v[0]))


def wrap(angle: float) -> float:
    return float((angle + np.pi) % (2 * np.pi) - np.pi)


def side_of(direction_base: np.ndarray) -> str:
    """Side of the object a grasp is on, seen from the robot: near, far, left, right (x forward, y left)."""
    if abs(direction_base[0]) >= abs(direction_base[1]):
        return "near" if direction_base[0] < 0 else "far"
    return "left" if direction_base[1] > 0 else "right"


def handle_end(axis_base: np.ndarray, s: float, lo: float, hi: float) -> str:
    """Part of a handle at position `s` along its axis (`lo`..`hi`): middle for the central third, else left / right
    (bar across the base frame's y) or upper / lower (bar along z)."""
    if abs(s - (lo + hi) / 2) < (hi - lo) / 6:
        return "middle"
    sign = 1.0 if s > (lo + hi) / 2 else -1.0
    if abs(axis_base[2]) > abs(axis_base[1]):
        return "upper" if sign * axis_base[2] > 0 else "lower"
    return "left" if sign * axis_base[1] > 0 else "right"
