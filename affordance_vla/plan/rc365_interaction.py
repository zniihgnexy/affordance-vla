"""The 3D interaction descriptor of one gripper moment, its geometric parts (AFFO-32, step 1 (5)).

A descriptor is computed in the gripper frame of the moment: origin at the middle of the two fingertips, x = the
closing line, z = the approach direction, y = z cross x (the RoboCasa gripper site axes). Everything is in metres and
float32 on disk; the arrays of one moment are:

- S1 sphere surface: `points` (N, 3), `normals` (N, 3, sign towards the centre), `is_target` (N,) bool,
  `finger_dist` (N,) distance to the nearest finger surface point, `geom` (N,) simulator geom ids; all non-robot
  surface points within `R_MAX_M` of the origin. A radius r <= R_MAX_M is a crop (`crop`).
- S2 interaction surface: `iface_points` (M, 3) points of space about equally far from a finger and from the target
  (|d_finger - d_target| <= IFACE_EPS_M, d_finger + d_target <= gap + IFACE_EPS_M, both within the extent),
  `iface_to_target` (M, 3) from each point to the nearest target surface point (the vectors AROS-style
  interaction surfaces give).
- S3 clearance: `clearance` (3,) from finger 1, finger 2 and the hand to the nearest non-target collision geom,
  capped at `CLEARANCE_CAP_M` (a negative value is a penetration).
- S4 contacts: `contact_pos`, `contact_normal` (C, 3) and `contact_force` (C,) (normal force, N) of the contacts
  between a finger and the target; `contact_finger` (C,) 0 or 1.
The motion part (S5) belongs to the event, not the moment (`motion_features` in rc365_interaction_features.py).

Only numpy and scipy are used.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

R_MAX_M = 0.10  # the largest sphere radius stored; the radii compared are crops of it
IFACE_EPS_M = 0.004  # how unequal the two distances of an interaction-surface point may be
IFACE_SPACING_M = 0.004  # grid spacing the interaction surface is searched on
IFACE_MAX_POINTS = 256
CLEARANCE_CAP_M = 0.30
POINT_CAP = 6000  # points stored per moment (a random subset above this; distances use all points)


def to_frame(world: np.ndarray, origin: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """World points in the frame whose origin and axes (columns of `rot`) are given."""
    return (np.atleast_2d(world) - origin) @ rot


def vector_to_frame(world: np.ndarray, rot: np.ndarray) -> np.ndarray:
    return np.atleast_2d(world) @ rot


def orient_to_centre(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Normals flipped so that each points towards the origin (the sign of a face normal is not reliable)."""
    flip = (normals * points).sum(axis=1) > 0
    return np.where(flip[:, None], -normals, normals)


def finger_distance(points: np.ndarray, finger_points: np.ndarray) -> np.ndarray:
    """Distance of every point to the nearest finger surface point."""
    if not len(finger_points):
        return np.full(len(points), np.inf)
    return cKDTree(finger_points).query(points)[0]


def interaction_surface(
    target: np.ndarray,
    fingers: np.ndarray,
    extent: float = R_MAX_M,
    spacing: float = IFACE_SPACING_M,
    eps: float = IFACE_EPS_M,
    max_points: int = IFACE_MAX_POINTS,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Points of space about equally far from the fingers and from the target, and the vector from each to the
    nearest target surface point.

    A grid of `spacing` over the cube of half side `extent` is cut to the points that are within `extent` of both
    surfaces, whose two distances differ by at most `eps`, and whose two distances add up to no more than the gap
    between the finger and the target plus `eps` (this drops the points that are merely far from both): when the
    fingers touch the target this is the contact patch, and before that the surface half way between them. At
    most `max_points` are kept (a seeded random subset). Empty arrays when either surface is empty."""
    if not len(target) or not len(fingers):
        return np.zeros((0, 3)), np.zeros((0, 3))
    axis = np.arange(-extent, extent + 1e-9, spacing)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    target_tree = cKDTree(target)
    d_target, which = target_tree.query(grid)
    d_finger, nearest_finger = cKDTree(fingers).query(grid)
    # gap: how far the finger point nearest to a grid point is from the target. On the segment between the two
    # surfaces d_finger + d_target equals the gap; far from both it is much larger.
    gap = target_tree.query(fingers)[0][nearest_finger]
    keep = (
        (np.maximum(d_target, d_finger) <= extent)
        & (np.abs(d_target - d_finger) <= eps)
        & (d_target + d_finger <= gap + eps)
    )
    points, to_target = grid[keep], target[which[keep]] - grid[keep]
    if len(points) > max_points:
        pick = np.sort(np.random.default_rng(seed).choice(len(points), max_points, replace=False))
        points, to_target = points[pick], to_target[pick]
    return points, to_target


def crop(moment: dict, radius: float) -> dict:
    """The moment with S1 cut to the points within `radius` and S2 to the points within `radius` of the origin."""
    keep = np.linalg.norm(moment["points"], axis=1) <= radius
    near = np.linalg.norm(moment["iface_points"], axis=1) <= radius
    out = dict(moment)
    for key in ("points", "normals", "is_target", "finger_dist", "geom"):
        out[key] = moment[key][keep]
    for key in ("iface_points", "iface_to_target"):
        out[key] = moment[key][near]
    return out


def distance_fields(points: np.ndarray, is_target: np.ndarray, radius: float, cells: int) -> np.ndarray:
    """(2, cells, cells, cells) float32: distance from each cell centre of the cube of half side `radius` to the
    nearest target surface point (channel 0) and to the nearest other surface point (channel 1), clipped at
    radius / 2 and divided by it (1 = nothing within that distance)."""
    edge = (np.arange(cells) + 0.5) / cells * 2 * radius - radius
    centres = np.stack(np.meshgrid(edge, edge, edge, indexing="ij"), axis=-1).reshape(-1, 3)
    out = np.ones((2, len(centres)), dtype=np.float32)
    for channel, mask in enumerate((is_target, ~is_target)):
        if mask.any():
            out[channel] = np.minimum(cKDTree(points[mask]).query(centres)[0] / (radius / 2), 1.0)
    return out.reshape(2, cells, cells, cells)


def point_set(moment: dict, radius: float, count: int, seed: int = 0) -> np.ndarray:
    """(count, 9) float32 for a point-set encoder: x, y, z / radius, the normal (sign towards the centre), is_target,
    distance to the nearest finger / radius, and a mask (1 for a real point, 0 for padding). More points than
    `count` are subsampled with a seeded rng; fewer are padded with zeros."""
    cut = crop(moment, radius)
    n = len(cut["points"])
    out = np.zeros((count, 9), dtype=np.float32)
    if n == 0:
        return out
    pick = np.sort(np.random.default_rng(seed).choice(n, count, replace=False)) if n > count else np.arange(n)
    p = cut["points"][pick]
    out[: len(pick), 0:3] = p / radius
    out[: len(pick), 3:6] = orient_to_centre(p, cut["normals"][pick])
    out[: len(pick), 6] = cut["is_target"][pick]
    out[: len(pick), 7] = np.minimum(cut["finger_dist"][pick] / radius, 2.0)
    out[: len(pick), 8] = 1.0
    return out
