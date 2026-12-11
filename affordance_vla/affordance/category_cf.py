"""Object-centric retargeting of a demonstrated gripper path to another grasp (AFFO-63, S4-1; numpy + scipy, no
simulator).

The minimal MimicGen-style transform used for the category-level paired counterfactuals. A demonstration has
`eef(t)`: the world pose of the gripper site, and `obj(t)`: the world pose of the object (mug body, drawer part body).
Two segments are retargeted:

- after the contact (`t >= event`): the gripper keeps its pose relative to the object, so the new path is
  `obj(t) obj(event)^-1 W_new` where `W_new` is the new grasp pose at the event (the post-contact motion is the
  object's own motion: lift and carry the mug, pull the part);
- before the contact: the source path moved by `D = W_new W_src^-1` (the change of the grasp), blended in with a smooth
  ramp over the last `ramp` steps, so that the start is unchanged and the arrival is exactly `W_new`.

Poses are 4x4 matrices. A new grasp is a rigid change of the demonstrated one in the object frame:
`rotate_about_axis` (mug: another azimuth on the ring) or `slide_along_axis` (drawer: another place on the handle).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

AZIMUTH_DEG = (-60.0, -30.0, 30.0, 60.0)  # mug: other azimuths on the ring (degrees about the vertical axis)
SHIFT_M = (-0.03, -0.015, 0.015, 0.03)  # mug: other places on the handle (metres along the vertical axis)
SLIDE_M = (-0.06, -0.03, 0.03, 0.06)  # drawer: other places along the handle (metres along the handle axis)
RAMP_STEPS = 40  # the change of the approach is blended in over this many steps before the contact


def make_pose(rot: np.ndarray, pos: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = rot
    out[:3, 3] = pos
    return out


def inv(pose: np.ndarray) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3] = pose[:3, :3].T
    out[:3, 3] = -pose[:3, :3].T @ pose[:3, 3]
    return out


def rotate_about_axis(grasp_obj: np.ndarray, axis: np.ndarray, centre: np.ndarray, angle_rad: float) -> np.ndarray:
    """The grasp (pose in the object frame) turned by `angle_rad` about the line through `centre` along `axis`."""
    turn = Rotation.from_rotvec(np.asarray(axis, float) / np.linalg.norm(axis) * angle_rad).as_matrix()
    move = make_pose(turn, np.asarray(centre, float) - turn @ np.asarray(centre, float))
    return move @ grasp_obj


def slide_along_axis(grasp_obj: np.ndarray, axis: np.ndarray, distance: float) -> np.ndarray:
    """The grasp (pose in the object frame) moved by `distance` along `axis`; the orientation is kept."""
    out = grasp_obj.copy()
    out[:3, 3] += np.asarray(axis, float) / np.linalg.norm(axis) * distance
    return out


def blend_poses(a: np.ndarray, b: np.ndarray, weight: float) -> np.ndarray:
    """Pose `weight` of the way from `a` to `b` (linear position, spherical rotation)."""
    if weight <= 0.0:
        return a.copy()
    if weight >= 1.0:
        return b.copy()
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix([a[:3, :3], b[:3, :3]]))
    return make_pose(slerp(weight).as_matrix(), (1 - weight) * a[:3, 3] + weight * b[:3, 3])


def smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def retarget(
    eef: np.ndarray,
    obj: np.ndarray,
    event: int,
    new_grasp_obj: np.ndarray,
    ramp: int = RAMP_STEPS,
    release: int | None = None,
) -> np.ndarray:
    """(T, 4, 4) gripper targets of the new grasp.

    `eef`, `obj`: (T, 4, 4) world poses of the demonstration; `event`: step of the contact; `new_grasp_obj`: the new
    grasp pose in the object frame at the event. Before the event the source path is moved by the change of the
    grasp and blended in over `ramp` steps; from the event on the grasp rides with the object; from `release` on (the
    gripper opens) the source retreat is moved so that it starts where the carried grasp ended.
    """
    to_obj = inv(obj[event])
    w_new = obj[event] @ new_grasp_obj
    change = w_new @ inv(eef[event])
    out = np.empty_like(eef)
    for t in range(len(eef)):
        if t >= event:
            out[t] = obj[t] @ to_obj @ w_new
        else:
            out[t] = blend_poses(eef[t], change @ eef[t], smoothstep(1.0 - (event - t) / max(ramp, 1)))
    if release is not None and release < len(eef):
        after = out[release] @ inv(eef[release])
        for t in range(release, len(eef)):
            out[t] = after @ eef[t]
    return out


def grasp_in_object(eef: np.ndarray, obj: np.ndarray, event: int) -> np.ndarray:
    """The demonstrated grasp: the gripper pose at the event in the object frame."""
    return inv(obj[event]) @ eef[event]


def pose_error(current: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """(position error in metres, rotation error in radians) between two world poses."""
    pos = float(np.linalg.norm(target[:3, 3] - current[:3, 3]))
    rot = float(np.linalg.norm(Rotation.from_matrix(target[:3, :3] @ current[:3, :3].T).as_rotvec()))
    return pos, rot
