"""Small numpy geometry used by the decoder and the metrics: lines, angles, planes. No simulator."""

from __future__ import annotations

import numpy as np

from affordance_vla.affordance.record import canonical_line, unit


def angle_deg(a, b) -> float:
    """Angle between two directions (arrows), 0..180 degrees."""
    return float(np.degrees(np.arccos(np.clip(float(unit(a) @ unit(b)), -1.0, 1.0))))


def line_angle_deg(a, b) -> float:
    """Angle between two undirected lines, 0..90 degrees."""
    return float(np.degrees(np.arccos(min(1.0, abs(float(unit(a) @ unit(b)))))))


def orthogonal_to(v, axis) -> np.ndarray:
    """`v` with its component along `axis` removed, as a unit vector (raises if v is parallel to the axis)."""
    v, axis = np.asarray(v, float), unit(axis)
    return unit(v - (v @ axis) * axis)


def fit_normal(points: np.ndarray, toward: np.ndarray) -> np.ndarray | None:
    """Unit normal of the plane through `points` (N, 3) by PCA, pointing toward the point `toward`; None if N < 6."""
    if len(points) < 6:
        return None
    centred = points - points.mean(axis=0)
    n = np.linalg.eigh(centred.T @ centred)[1][:, 0]
    return n if n @ (toward - points.mean(axis=0)) > 0 else -n


def image_line_plane_normal(camera, point_base: np.ndarray, theta: float) -> np.ndarray:
    """Normal (base frame, unit) of the plane that holds every 3D line through `point_base` whose image at that point
    has the image angle `theta` (atan2(dv, du)): the back-projection of the 2D line. A 3D line direction l (camera
    coordinates) at the point (x, y, z) has image direction (fx (lx z - x lz), fy (ly z - y lz)); setting its cross
    product with (cos t, sin t) to zero is linear in l."""
    K = np.asarray(camera.K, float)
    x, y, z = (np.asarray(point_base, float) - camera.centre) @ camera.R
    du, dv = np.cos(theta), np.sin(theta)
    n_cam = np.array([dv * K[0, 0] * z, -du * K[1, 1] * z, -dv * K[0, 0] * x + du * K[1, 1] * y])
    return unit(camera.R @ n_cam)


def image_angle_of_line(camera, points: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Image angle t (atan2(dv, du)) at base-frame `points` (..., 3) of a 3D line direction `line`: the inverse of
    `image_line_plane_normal` (derivative of the projection along l). NaN where the line points along the view ray."""
    K = np.asarray(camera.K, float)
    cam = (np.asarray(points, float) - camera.centre) @ camera.R
    lc = camera.R.T @ np.asarray(line, float)
    x, y, z = cam[..., 0], cam[..., 1], cam[..., 2]
    du = K[0, 0] * (lc[0] * z - x * lc[2]) / z**2
    dv = K[1, 1] * (lc[1] * z - y * lc[2]) / z**2
    t = np.arctan2(dv, du)
    return np.where(np.hypot(du, dv) > 1e-9, t, np.nan)


def line_through_planes(n1, n2, min_deg: float) -> np.ndarray | None:
    """The line where two planes with normals n1, n2 meet (canonical sign), or None if the planes are within
    `min_deg` of each other (the intersection is then not determined by them)."""
    if line_angle_deg(n1, n2) < min_deg:
        return None
    return np.asarray(canonical_line(np.cross(n1, n2)))


def axis_line_distance(point, axis_point, axis_dir) -> float:
    """Distance of `point` from the infinite line through `axis_point` with direction `axis_dir`."""
    d = np.asarray(point, float) - np.asarray(axis_point, float)
    u = unit(axis_dir)
    return float(np.linalg.norm(d - (d @ u) * u))
