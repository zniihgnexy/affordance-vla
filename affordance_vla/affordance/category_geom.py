"""Checks of a category-level label that need no demonstration (AFFO-63, S4-1, round 2; numpy only).

For an instance in a scene (surface points in the body frame, the label's contact point, closing line, approach) the
numbers that say whether the label sits on the right part and points the right way, read from the geometry alone:

- `contact_to_surface_cm`: distance of the contact point to the instance's surface;
- `on_part`: the contact point is within `ON_PART_M` of the surface AND the nearest surface point belongs to the part
  that is grasped: for a mug the handle (the points beyond `handle_align.HANDLE_X0` in the category frame fitted to the
  surface alone, `plan.category_frame.fit_frame`), for a drawer handle the instance itself (its surface is the handle);
- `closing_vs_handle_axis_deg`: the angle between the closing line and the handle's long axis (the principal axis of
  the handle's points). A gripper closing across a bar has 90 degrees; the number is in [0, 90];
- `motion_vs_joint_deg`: drawer, the angle between the category's motion direction and the scene's slide joint axis
  (as lines, [0, 90]); `open_sign_ok`: the sign the label gives the motion is the direction in which the joint's range
  has more room from its current value.

None of these reads a demonstration, and none changes the alignment of the method.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from affordance_vla.plan.category_frame import fit_frame
from affordance_vla.plan.handle_align import handle_mask

ON_PART_M = 0.015


def line_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Angle between two lines (sign-free), degrees in [0, 90]."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    c = abs(float(a @ b)) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(c, 0.0, 1.0))))


def principal_axis(points: np.ndarray) -> np.ndarray:
    """Unit long axis of a point set."""
    pts = np.asarray(points, float)
    axis = np.linalg.svd(pts - pts.mean(0), full_matrices=False)[2][0]
    return axis / np.linalg.norm(axis)


def mug_handle_points(points: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Boolean mask of the mug's handle points (body frame): the points beyond the body in the category frame fitted to
    the surface alone."""
    frame = fit_frame(points, up)
    return handle_mask(frame.point_to_category(np.asarray(points, float)))


def part_numbers(
    kind: str, points: np.ndarray, up: np.ndarray | None, centre: np.ndarray, point: np.ndarray, closing
) -> dict:
    """The geometry numbers of one label on one instance (all in the body frame). `centre`: the label's grasp centre,
    `point`: its contact point on the surface; `closing`: the closing line."""
    pts = np.asarray(points, float)
    tree = cKDTree(pts)
    d, i = tree.query(np.asarray(point, float))
    d_centre, _ = tree.query(np.asarray(centre, float))
    if kind == "mug_handle":
        mask = mug_handle_points(pts, up)
        handle = pts[mask]
        on = bool(d <= ON_PART_M and mask[i])
    else:
        handle = pts
        on = bool(d <= ON_PART_M)
    axis = principal_axis(handle) if len(handle) >= 3 else np.full(3, np.nan)
    return {
        "contact_to_surface_cm": 100 * float(d),
        "centre_to_surface_cm": 100 * float(d_centre),
        "on_part": on,
        "handle_points": int(len(handle)),
        "closing_vs_handle_axis_deg": line_angle_deg(closing, axis) if np.isfinite(axis).all() else float("nan"),
    }


def open_direction_sign(q: float, lo: float, hi: float) -> float:
    """+1 if the joint has more room towards `hi` than towards `lo` from `q`, else -1 (the way a drawer opens)."""
    return 1.0 if (hi - q) >= (q - lo) else -1.0


def motion_numbers(
    direction: np.ndarray, joint_axis: np.ndarray, label_sign: float, q: float, lo: float, hi: float
) -> dict:
    """Drawer: the label's motion direction against the scene's slide joint (both in one frame)."""
    return {
        "motion_vs_joint_deg": line_angle_deg(direction, joint_axis),
        "open_sign_ok": bool(label_sign == open_direction_sign(q, lo, hi)),
    }
