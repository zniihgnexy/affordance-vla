"""The category-level interaction field (AFFO-63, S4-1): demonstrated grasps of many instances of one category,
summed in a
shared coordinate system, and carried to any instance of the category.

Same machinery as AFFO-15 / AFFO-18 (`plan/category_transfer.py`, `plan/rc365_symmetry.py`, `plan/handle_align.py`; they
are imported, not changed), extended with two vector fields the labels need and the old map did not carry:

- `approach`: the gripper's approach axis a (palm towards fingertips), weight-summed;
- `offset`: grasp centre minus the contact point on the surface, weight-summed, so a label can say where the gripper
  centre goes, not only which surface point is touched;
- `path`: the direction the gripper travelled over the steps before the grasp (what the plan's approach slice means).

Frames and units. Every point is in metres. A source or target instance is given in its own body frame; the category
frame (`CategoryFrame`: origin, rotation, scale) maps it to the shared coordinates. Closing axes are lines and move
like surface normals (S^-1 R d); approach, offset and path are vectors and move like vectors (S R v). The ring
treatment and the handle-length alignment are exactly those of AFFO-18 (alignment method unchanged).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np
from scipy.spatial import cKDTree

from affordance_vla.plan import rc365_symmetry as sym
from affordance_vla.plan.category_frame import CategoryFrame
from affordance_vla.plan.category_transfer import MAX_DISTANCE
from affordance_vla.plan.interaction_labels import contact_weights, dominant_axis
from affordance_vla.sim.object_surface import Surface


@dataclass(frozen=True)
class CategoryGrasp:
    """One demonstrated grasp in its instance's body frame (metres, unit vectors)."""

    centre: np.ndarray  # grasp centre: the middle of the two fingertips
    closing: np.ndarray  # closing line
    approach: np.ndarray  # approach axis
    path: np.ndarray  # unit direction of the gripper's travel just before the grasp (zeros if it hardly moved)


@dataclass(frozen=True)
class CategorySource:
    """One source instance: name, surface, category frame and its grasps."""

    name: str
    surface: Surface
    frame: CategoryFrame
    grasps: tuple[CategoryGrasp, ...]
    robot: tuple[np.ndarray, ...] = ()  # robot base in the body frame, one per grasp (ring window)


@dataclass(frozen=True)
class CategoryField:
    """The summed grasps on the sources' surface points, in the category frame."""

    points: np.ndarray  # (M, 3)
    total: np.ndarray  # (M,) summed contact weight
    tensor: np.ndarray  # (M, 3, 3) summed d d^T of the closing lines
    approach: np.ndarray  # (M, 3) weight-summed approach vectors
    offset: np.ndarray  # (M, 3) weight-summed (centre - nearest surface point)
    path: np.ndarray  # (M, 3) weight-summed approach-path vectors
    grasps: int
    sources: tuple[str, ...]


@dataclass(frozen=True)
class Carried:
    """The field on one instance's surface (body frame): per point score in [0, 1] and the dominant quantities."""

    points: np.ndarray
    score: np.ndarray
    axis: np.ndarray  # closing line (zeros where untouched)
    agreement: np.ndarray
    approach: np.ndarray  # unit approach axis, zeros where untouched
    offset: np.ndarray  # centre minus surface point, metres
    path: np.ndarray  # unit approach-path direction, zeros where no source moved


def _unit_rows(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-9, v / np.maximum(n, 1e-9), 0.0)


def vec_to_category(frame: CategoryFrame, v: np.ndarray) -> np.ndarray:
    return (np.asarray(v) @ frame.rotation.T) * frame.scale


def vec_from_category(frame: CategoryFrame, v: np.ndarray) -> np.ndarray:
    return (np.asarray(v) / frame.scale) @ frame.rotation


def ring_filled(sources: Sequence[CategorySource], handle: bool, copies: int = sym.RING_COPIES) -> list[CategorySource]:
    """The ring treatment of AFFO-15 on sources with `path`: a body grasp is repeated around the vertical axis; a handle
    grasp stays. Same rule and constants as `rc365_symmetry.RingTreatment` (verified equal by a test)."""
    out = []
    for item in sources:
        grasps = []
        for g in item.grasps:
            home = float(sym.azimuth(item.frame, g.centre)[0])
            if handle and abs(np.degrees(home)) <= sym.HANDLE_ZONE_DEG:
                grasps.append(g)
                continue
            for k in range(copies):
                angle = 2 * np.pi * k / copies
                if handle and abs(np.degrees(sym.wrap(home + angle))) <= sym.HANDLE_ZONE_DEG:
                    continue
                grasps.append(_turn(item.frame, g, angle))
        out.append(replace(item, grasps=tuple(grasps)))
    return out


def _turn(frame: CategoryFrame, g: CategoryGrasp, angle: float) -> CategoryGrasp:
    c, s = np.cos(angle), np.sin(angle)
    turn = frame.rotation.T @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ frame.rotation
    return CategoryGrasp(
        frame.origin + turn @ (g.centre - frame.origin), turn @ g.closing, turn @ g.approach, turn @ g.path
    )


def build_field(sources: Sequence[CategorySource]) -> CategoryField:
    """Sum the grasps of every source in the category frame (`plan/category_transfer.category_map` plus the vector
    fields)."""
    if not sources or not all(s.grasps for s in sources):
        raise ValueError("every source needs at least one grasp")
    pts, tot, ten, app, off, pth = [], [], [], [], [], []
    for s in sources:
        w = np.stack([contact_weights(s.surface, g) for g in s.grasps])  # (G, N)
        closings = s.frame.axis_to_category(np.stack([g.closing for g in s.grasps]))
        ten.append(np.einsum("gn,gi,gj->nij", w, closings, closings))
        tot.append(w.sum(0))
        approaches = vec_to_category(s.frame, np.stack([g.approach for g in s.grasps]))
        paths = vec_to_category(s.frame, np.stack([g.path for g in s.grasps]))
        offsets = []
        tree = cKDTree(s.surface.points)
        for g in s.grasps:
            _, k = tree.query(g.centre)
            offsets.append(g.centre - s.surface.points[k])
        offsets = vec_to_category(s.frame, np.stack(offsets))
        app.append(w.T @ approaches)
        off.append(w.T @ offsets)
        pth.append(w.T @ paths)
        pts.append(s.frame.point_to_category(s.surface.points))
    return CategoryField(
        np.concatenate(pts),
        np.concatenate(tot),
        np.concatenate(ten),
        np.concatenate(app),
        np.concatenate(off),
        np.concatenate(pth),
        sum(len(s.grasps) for s in sources),
        tuple(s.name for s in sources),
    )


def carry(
    field: CategoryField,
    frame: CategoryFrame,
    surface: Surface,
    max_distance: float = MAX_DISTANCE,
    tree: cKDTree | None = None,
) -> Carried:
    """The field on another instance: every surface point takes the nearest summed point of the field (as
    `transfer_nearest`; points farther than `max_distance` category units score 0). Directions go back to the body
    frame."""
    dist, near = (tree or cKDTree(field.points)).query(frame.point_to_category(surface.points))
    reached = dist <= max_distance
    total = np.where(reached, field.total[near], 0.0)
    tensor = np.where(reached[:, None, None], field.tensor[near], 0.0)
    axis, agreement = dominant_axis(tensor)
    touched = np.linalg.norm(axis, axis=1) > 0
    axis[touched] = frame.axis_from_category(axis[touched])
    safe = np.maximum(total, 1e-12)[:, None]
    ok = (total > 0)[:, None]

    def back(v):
        mean = np.where(ok, v[near] / safe, 0.0)
        return vec_from_category(frame, mean)

    approach = _unit_rows(back(field.approach))
    path = _unit_rows(back(field.path))
    offset = back(field.offset)
    score = total / total.max() if total.max() > 0 else total
    return Carried(surface.points, score, axis, agreement, approach, offset, path)


def window_by_robot(
    carried: Carried, frame: CategoryFrame, robot: np.ndarray, handle: bool, window_deg: float = sym.WINDOW_DEG
) -> Carried:
    """The ring window of AFFO-15: keep the half of the body facing the robot and the handle zone (score 0
    elsewhere)."""
    az = sym.azimuth(frame, carried.points)
    keep = np.abs(sym.wrap(az - sym.azimuth(frame, np.asarray(robot))[0])) <= np.radians(window_deg)
    if handle:
        keep |= np.abs(np.degrees(az)) <= sym.HANDLE_ZONE_DEG
    return replace(carried, score=np.where(keep, carried.score, 0.0))
