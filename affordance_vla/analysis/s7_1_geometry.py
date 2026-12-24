"""The geometric default direction at a contact point, from the instance's surface alone (AFFO-89, S7-1; numpy).

PRE-REGISTERED (committed before any residual or outcome of S7-1 was computed). Definition, in the instance's body
frame:
* `S` = surface points with face normals (3000 per instance), `c` = the contact point.
* `N(c)` = the points within `neighbour_radius_m` of `c` (the `min_neighbours` nearest if fewer).
* `p0` = the surface point nearest to `c`; `n` = its face normal, turned to point away from the centroid of `S`
  (outward normal).
* `lambda1 >= lambda2 >= lambda3`, `e1, e2, e3` = principal variances / axes of the positions in `N(c)`. The patch
  is bar-like (a
  handle) when `sqrt(lambda1 / lambda2) >= bar_elongation`, wall-like otherwise.
* closing line default = `n` for a wall-like patch; `n` made perpendicular to the bar axis `e1` for a bar-like one
  (fingers close across
  the bar). If that vector is shorter than 1e-6 the line `e2` is used.
* approach default (a direction) = `-n`: the hand travels towards the surface against the outward normal.
Residuals: closing line against the default, 0-90 degrees; approach against its default as a direction (0-180) and
as a line (0-90).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Default:
    closing: np.ndarray  # unit line
    approach: np.ndarray  # unit direction
    normal: np.ndarray  # outward unit normal
    axes: np.ndarray  # (3, 3) rows e1, e2, e3 of the local patch
    bar_like: bool
    n_neighbours: int


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def line_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Angle between two undirected lines, 0-90."""
    return float(np.degrees(np.arccos(min(1.0, abs(float(np.asarray(a) @ np.asarray(b)))))))


def direction_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Angle between two directions, 0-180."""
    return float(np.degrees(np.arccos(np.clip(float(np.asarray(a) @ np.asarray(b)), -1.0, 1.0))))


def geometric_default(points: np.ndarray, normals: np.ndarray, contact: np.ndarray, radius_m: float = 0.015,
                      min_neighbours: int = 20, bar_elongation: float = 2.0) -> Default:
    points, normals, contact = np.asarray(points, float), np.asarray(normals, float), np.asarray(contact, float)
    dist = np.linalg.norm(points - contact, axis=1)
    near = np.flatnonzero(dist <= radius_m)
    if len(near) < min_neighbours:
        near = np.argsort(dist)[:min_neighbours]
    nearest = int(np.argmin(dist))
    n = _unit(normals[nearest])
    if n @ (points[nearest] - points.mean(axis=0)) < 0:
        n = -n
    centred = points[near] - points[near].mean(axis=0)
    values, vectors = np.linalg.eigh(centred.T @ centred / len(near))
    values, axes = values[::-1], vectors[:, ::-1].T  # descending
    bar = bool(np.sqrt(values[0] / max(values[1], 1e-18)) >= bar_elongation)
    closing = n
    if bar:
        across = n - (n @ axes[0]) * axes[0]
        closing = _unit(across) if np.linalg.norm(across) > 1e-6 else axes[1]
    return Default(closing, -n, n, axes, bar, int(len(near)))
