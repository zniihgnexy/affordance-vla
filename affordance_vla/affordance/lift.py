"""Layer 2: depth + camera calibration -> 3D points in the robot base frame; merging views; how well they agree."""

from __future__ import annotations

import numpy as np

from affordance_vla.affordance.schema import Camera, PointMap, ViewMap


def pixel_grid(h: int, w: int, patch: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Centres (u, v) of every cell of an (h, w) grid whose cells are `patch` pixels wide, each (h, w)."""
    v, u = np.mgrid[0:h, 0:w]
    return (u + 0.5) * patch, (v + 0.5) * patch


def lift_depth(camera: Camera, depth: np.ndarray, patch: int = 1) -> np.ndarray:
    """(H, W, 3) base-frame points of a depth image (z-depth along the optical axis); NaN where depth is not > 0."""
    h, w = depth.shape
    u, v = pixel_grid(h, w, patch)
    K = np.asarray(camera.K, float)
    z = np.where(depth > 0, depth, np.nan)
    cam = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], axis=-1)
    return cam @ camera.R.T + camera.centre


def project(camera: Camera, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates (N, 2) and z-depth (N,) of base-frame points (N, 3); NaN pixels behind the camera."""
    pts = np.atleast_2d(np.asarray(points, float))
    cam = (pts - camera.centre) @ camera.R
    z = cam[:, 2]
    K = np.asarray(camera.K, float)
    safe = np.where(z > 1e-6, z, np.nan)
    return np.stack([K[0, 0] * cam[:, 0] / safe + K[0, 2], K[1, 1] * cam[:, 1] / safe + K[1, 2]], axis=-1), z


def to_point_map(views: list[ViewMap]) -> PointMap:
    pts = [lift_depth(v.camera, v.depth, v.patch) for v in views]
    return PointMap([v.camera for v in views], pts, [v.valid & np.isfinite(p).all(-1) for v, p in zip(views, pts)])


def merge_points(pm: PointMap, mask: list[np.ndarray] | None = None) -> np.ndarray:
    """All valid points of all views (and, if given, inside the per-view masks) as one (N, 3) array."""
    out = []
    for k, (p, ok) in enumerate(zip(pm.points, pm.valid)):
        use = ok if mask is None else ok & mask[k]
        out.append(p[use])
    return np.concatenate(out) if out else np.zeros((0, 3))


def view_agreement(pm: PointMap, masks: list[np.ndarray], max_m: float = 0.10) -> dict:
    """How well two views agree in 3D on the pixels inside `masks` (e.g. the pixels of one instance): for every point
    of view 0 the distance to the nearest point of view 1 and vice versa (the two surfaces are sampled differently, so
    the distance is not zero for a perfect map; it is the number to compare a learned map against).
    Returns median / mean / 90th percentile in metres, the number of points and `overlap`, the fraction of points with a
    neighbour within `max_m` in the other view."""
    from scipy.spatial import cKDTree

    if len(pm.points) < 2:
        raise ValueError("view agreement needs two views")
    a, b = (
        merge_points(PointMap(pm.cameras[:1], pm.points[:1], pm.valid[:1]), masks[:1]),
        merge_points(PointMap(pm.cameras[1:2], pm.points[1:2], pm.valid[1:2]), masks[1:2]),
    )
    if len(a) == 0 or len(b) == 0:
        return {"n": 0, "median_m": None, "mean_m": None, "p90_m": None, "overlap": 0.0}
    da, db = cKDTree(b).query(a)[0], cKDTree(a).query(b)[0]
    both = np.concatenate([da, db])
    near = both <= max_m
    if not near.any():
        return {"n": int(len(both)), "median_m": None, "mean_m": None, "p90_m": None, "overlap": 0.0}
    return {
        "n": int(len(both)),
        "median_m": float(np.median(both[near])),
        "mean_m": float(both[near].mean()),
        "p90_m": float(np.percentile(both[near], 90)),
        "overlap": float(near.mean()),
    }
