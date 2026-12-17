"""Registering an observed mug to the category frame, from depth only (AFFO-71, S5-2, route B; numpy and scipy).

Input: the two depth images with their cameras (base frame, z up). Nothing else: no instance name, pose, segmentation
or truth record (`s5_bench.NOT_INPUTS`). Steps, each a function here:

1. `lift_views`: depth -> points in the base frame, cropped to the workspace;
2. `table_height` and `above_table`: the dominant horizontal surface in the working height range is the counter;
   what is more than `plane_tol_m` above it is kept (a horizontal plane because the base frame is gravity aligned);
3. `clusters`: connected components of the kept points (gap `cluster_gap_m`), the object candidates;
4. `fit_body`: a robust circle (RANSAC, then a least-squares refit) of the cluster's wall points seen from above gives
   the vertical axis and the body radius; the top of the cluster gives the height;
5. `handle_azimuth`: the points outside the wall by `handle_margin_m` are handle candidates; the handle is the densest
   azimuth window (half-width `handle_window_deg`) among them, its azimuth the mean direction of the points in it,
   or the handle is not visible. (The full surface's own frame uses the farthest 5 % of all points,
   `category_frame.fit_frame`;
   with a partial view and stray depth-edge points that rule picked the wrong side, so the window is used.)

`category_register_pred.py` turns the fit into the category frame and reads the label off the category map.
Every default below is registered in `configs/affordance/s5_register.yaml` (that file is the source of the numbers).
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from affordance_vla.affordance.lift import lift_depth
from affordance_vla.affordance.schema import Camera


@dataclass(frozen=True)
class RegisterConfig:
    crop_x_m: tuple[float, float] = (-0.1, 1.2)  # workspace in the base frame
    crop_y_m: tuple[float, float] = (-0.8, 0.8)
    table_z_m: tuple[float, float] = (0.55, 1.25)  # the counter is looked for in this height range
    table_bin_m: float = 0.005
    plane_tol_m: float = 0.012  # points within this of the counter are the counter
    max_above_m: float = 0.30  # points higher than this above the counter are not an object on it
    cluster_gap_m: float = 0.011
    min_cluster_points: int = 40
    height_m: tuple[float, float] = (0.05, 0.17)  # a mug's height
    radius_m: tuple[float, float] = (0.025, 0.065)  # a mug body's radius
    wall_band_m: tuple[float, float] = (
        0.02,
        0.012,
    )  # wall points: above the counter by the first, below the top by the second
    circle_tol_m: float = 0.005
    ransac_iters: int = 400
    handle_margin_m: float = 0.012
    handle_min_points: int = 6
    handle_window_deg: float = (
        30.0  # the handle is the densest azimuth window of this half-width among the outside points
    )
    seed: int = 0

    @classmethod
    def from_dict(cls, d: dict) -> RegisterConfig:
        known = {f.name for f in fields(cls)}
        extra = set(d) - known
        if extra:
            raise ValueError(f"unknown register parameters {sorted(extra)}")
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})


@dataclass(frozen=True)
class BodyFit:
    centre: np.ndarray  # (2,) vertical axis in the base frame (x, y), metres
    radius: float
    z_bottom: float  # the counter's height under it
    z_top: float  # highest point
    inliers: int  # wall points within tolerance of the circle
    wall_points: int
    rms_m: float  # of the inliers

    @property
    def height(self) -> float:
        return self.z_top - self.z_bottom

    @property
    def inlier_share(self) -> float:
        return self.inliers / max(self.wall_points, 1)


def lift_views(views: dict, cfg: RegisterConfig, masks: list[np.ndarray] | None = None) -> np.ndarray:
    """(N, 3) base-frame points of both views (`depth` (2, H, W), `K` (2, 3, 3), `T` (2, 4, 4); other keys are
    ignored), cropped to the workspace.
    `masks` (per view, bool) keeps only those pixels: the known-target upper bound, never a prediction."""
    out = []
    for v in range(len(views["depth"])):
        depth = views["depth"][v]
        cam = Camera(f"view{v}", np.asarray(views["K"][v]), np.asarray(views["T"][v]), depth.shape)
        pts = lift_depth(cam, depth)
        ok = np.isfinite(pts).all(-1) if masks is None else np.isfinite(pts).all(-1) & masks[v]
        out.append(pts[ok])
    p = np.concatenate(out)
    keep = (
        (p[:, 0] >= cfg.crop_x_m[0])
        & (p[:, 0] <= cfg.crop_x_m[1])
        & (p[:, 1] >= cfg.crop_y_m[0])
        & (p[:, 1] <= cfg.crop_y_m[1])
    )
    return p[keep]


def table_height(points: np.ndarray, cfg: RegisterConfig) -> float | None:
    """The counter's height: the fullest bin of the heights in `table_z_m`, refined by the median of its points."""
    z = points[:, 2]
    z = z[(z >= cfg.table_z_m[0]) & (z <= cfg.table_z_m[1])]
    if len(z) < 100:
        return None
    edges = np.arange(cfg.table_z_m[0], cfg.table_z_m[1] + cfg.table_bin_m, cfg.table_bin_m)
    counts, _ = np.histogram(z, edges)
    k = int(np.argmax(counts))
    near = z[np.abs(z - 0.5 * (edges[k] + edges[k + 1])) <= cfg.table_bin_m]
    return float(np.median(near))


def above_table(points: np.ndarray, z_table: float, cfg: RegisterConfig) -> np.ndarray:
    z = points[:, 2] - z_table
    return points[(z > cfg.plane_tol_m) & (z < cfg.max_above_m)]


def clusters(points: np.ndarray, cfg: RegisterConfig) -> list[np.ndarray]:
    """Index arrays of the connected components of `points` (gap `cluster_gap_m`), biggest first, small ones dropped."""
    if len(points) == 0:
        return []
    pairs = cKDTree(points).query_pairs(cfg.cluster_gap_m, output_type="ndarray")
    n = len(points)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    groups = [np.flatnonzero(label == k) for k in np.unique(label)]
    groups = [g for g in groups if len(g) >= cfg.min_cluster_points]
    return sorted(groups, key=len, reverse=True)


def _circle(p: np.ndarray) -> tuple[np.ndarray, float] | None:
    """Circle through three 2D points, or None if they are (nearly) collinear."""
    a = 2 * (p[1] - p[0])
    b = 2 * (p[2] - p[0])
    rhs = np.array([p[1] @ p[1] - p[0] @ p[0], p[2] @ p[2] - p[0] @ p[0]])
    m = np.stack([a, b])
    if abs(np.linalg.det(m)) < 1e-9:
        return None
    c = np.linalg.solve(m, rhs)
    return c, float(np.linalg.norm(p[0] - c))


def _kasa(xy: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares circle (algebraic fit) of 2D points."""
    a = np.c_[2 * xy, np.ones(len(xy))]
    sol = np.linalg.lstsq(a, (xy**2).sum(1), rcond=None)[0]
    c = sol[:2]
    return c, float(np.sqrt(max(sol[2] + c @ c, 0.0)))


def fit_body(points: np.ndarray, z_table: float, cfg: RegisterConfig) -> BodyFit | None:
    """The body circle of a cluster (see the module doc); None if there is no plausible one."""
    z_top = float(points[:, 2].max())
    z = points[:, 2]
    wall = points[(z >= z_table + cfg.wall_band_m[0]) & (z <= z_top - cfg.wall_band_m[1])][:, :2]
    if len(wall) < 12:
        return None
    rng = np.random.default_rng(cfg.seed)
    best: tuple[int, np.ndarray, float] | None = None
    for _ in range(cfg.ransac_iters):
        c = _circle(wall[rng.choice(len(wall), 3, replace=False)])
        if c is None or not cfg.radius_m[0] <= c[1] <= cfg.radius_m[1]:
            continue
        n = int((np.abs(np.linalg.norm(wall - c[0], axis=1) - c[1]) < cfg.circle_tol_m).sum())
        if best is None or n > best[0]:
            best = (n, c[0], c[1])
    if best is None:
        return None
    for _ in range(2):  # refit on the inliers, then count again
        d = np.abs(np.linalg.norm(wall - best[1], axis=1) - best[2])
        inl = wall[d < cfg.circle_tol_m]
        if len(inl) < 8:
            return None
        centre, radius = _kasa(inl)
        best = (len(inl), centre, radius)
    d = np.abs(np.linalg.norm(wall - best[1], axis=1) - best[2])
    inl = d < cfg.circle_tol_m
    if not cfg.radius_m[0] <= best[2] <= cfg.radius_m[1]:
        return None
    return BodyFit(best[1], best[2], z_table, z_top, int(inl.sum()), len(wall), float(np.sqrt((d[inl] ** 2).mean())))


def handle_azimuth(points: np.ndarray, fit: BodyFit, cfg: RegisterConfig) -> tuple[float, int] | None:
    """(azimuth in radians around the vertical axis, number of handle points), or None when the handle is not visible:
    fewer than `handle_min_points` points lie outside the wall by `handle_margin_m` within one azimuth window."""
    radial = points[:, :2] - fit.centre
    dist = np.linalg.norm(radial, axis=1)
    out = np.flatnonzero(dist > fit.radius + cfg.handle_margin_m)
    if len(out) < cfg.handle_min_points:
        return None
    angle = np.arctan2(radial[out, 1], radial[out, 0])
    half = np.radians(cfg.handle_window_deg)
    centres = np.radians(np.arange(-180, 180, 5.0))
    wrapped = np.abs(np.angle(np.exp(1j * (angle[None, :] - centres[:, None]))))
    counts = (wrapped <= half).sum(axis=1)
    k = int(np.argmax(counts))
    if counts[k] < cfg.handle_min_points:
        return None
    inside = wrapped[k] <= half
    weight = dist[out][inside] - fit.radius
    mean = (np.exp(1j * angle[inside]) * weight).sum() / weight.sum()
    return float(np.angle(mean)), int(inside.sum())
