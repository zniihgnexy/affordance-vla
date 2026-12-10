"""Two depth images -> the point set the point head reads (AFFO-72, S5-3; numpy only, no simulator).

Input: what a benchmark frame offers a prediction (`s5_bench.load_inputs`): RGB, metric depth, intrinsics K and the
camera pose T in the robot base frame, per view. Steps, all deterministic given the seed:
  1. lift every pixel with depth > 0 to the base frame (`lift.lift_depth`), keep the points inside the crop box (the
     workspace in front of the robot: base-frame metres, no scene knowledge);
  2. normals from the depth grid (cross product of the central differences of the lifted pixels), toward the camera;
  3. voxel downsampling: the finest voxel of `voxels_m` that leaves at most `n` voxels, one random point per voxel;
  4. exactly `n` points: if fewer remain, points are repeated and `pad` marks the repeats (no loss on them).
Per point: xyz, rgb, normal, the view, the pixel (v, u) and the cell of the 16 x 16 patch grid of the frozen encoder
that the pixel falls in (`cell` = view * 256 + row * 16 + col): the VLM feature of the point is `feats[view, cell]`.
"""

from __future__ import annotations

import numpy as np

from affordance_vla.affordance.lift import lift_depth
from affordance_vla.affordance.schema import Camera

GRID = 16  # patches per image side of the encoder (224 px / 14 px)


def lift_views(depth: np.ndarray, K: np.ndarray, T: np.ndarray) -> np.ndarray:
    """(V, H, W) depth -> (V, H, W, 3) base-frame points, NaN where depth is not > 0."""
    h, w = depth.shape[1:]
    return np.stack([lift_depth(Camera(f"v{v}", K[v], T[v], (h, w)), depth[v]) for v in range(len(depth))])


def normals_from_grid(points: np.ndarray, centre: np.ndarray) -> np.ndarray:
    """(H, W, 3) lifted pixels -> unit normals (H, W, 3) pointing toward `centre` (the camera); NaN where a neighbour
    is missing."""
    du = np.full_like(points, np.nan)
    dv = np.full_like(points, np.nan)
    du[:, 1:-1] = points[:, 2:] - points[:, :-2]
    dv[1:-1] = points[2:] - points[:-2]
    n = np.cross(du, dv)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    n = n / np.where(norm > 1e-12, norm, np.nan)
    flip = np.einsum("hwc,hwc->hw", n, centre - points) < 0
    return np.where(flip[..., None], -n, n)


def voxel_keep(points: np.ndarray, voxel: float, order: np.ndarray) -> np.ndarray:
    """Indices (into `points`) of one point per voxel; the point kept in a voxel is the first in `order`."""
    keys = np.floor(points[order] / voxel).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return np.sort(order[first])


def sample_points(inputs: dict, cfg: dict, seed: int = 0) -> dict:
    """The point set of one frame; `cfg` is the `points` block of the config (`n`, `voxels_m`, `crop_min`,
    `crop_max`)."""
    pts = lift_views(inputs["depth"], inputs["K"], inputs["T"])
    views, h, w = pts.shape[:3]
    centres = [np.asarray(inputs["T"][v])[:3, 3] for v in range(views)]
    normals = np.stack([normals_from_grid(pts[v], centres[v]) for v in range(views)])
    lo, hi = np.asarray(cfg["crop_min"]), np.asarray(cfg["crop_max"])
    ok = np.isfinite(pts).all(-1) & (pts >= lo).all(-1) & (pts <= hi).all(-1)
    view, vv, uu = np.nonzero(ok)
    xyz = pts[view, vv, uu]
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(xyz))
    keep = np.arange(len(xyz))
    voxel = 0.0
    for voxel in cfg["voxels_m"]:
        keep = voxel_keep(xyz, voxel, order)
        if len(keep) <= cfg["n"]:
            break
    if len(keep) > cfg["n"]:  # even the coarsest voxel leaves too many
        keep = np.sort(rng.choice(keep, cfg["n"], replace=False))
    pad = np.zeros(cfg["n"], bool)
    if len(keep) < cfg["n"]:
        extra = rng.choice(keep, cfg["n"] - len(keep), replace=True)
        pad[len(keep) :] = True
        keep = np.concatenate([keep, extra])
    shuffle = rng.permutation(cfg["n"])  # the net takes its first points as centres: they must be a random subset
    keep, pad = keep[shuffle], pad[shuffle]
    view, vv, uu = view[keep], vv[keep], uu[keep]
    nrm = normals[view, vv, uu]
    nrm = np.where(np.isfinite(nrm), nrm, 0.0)
    patch = h // GRID
    return {
        "xyz": xyz[keep].astype(np.float32),
        "rgb": np.asarray(inputs["rgb"])[view, vv, uu].astype(np.uint8),
        "normal": nrm.astype(np.float32),
        "view": view.astype(np.int8),
        "pix": np.stack([vv, uu], axis=1).astype(np.int16),
        "cell": (view * GRID * GRID + (vv // patch) * GRID + uu // patch).astype(np.int32),
        "pad": pad,
        "voxel_m": float(voxel),
    }


def gather_labels(pointset: dict, labels: dict) -> dict:
    """The per-pixel labels of a training frame (`score` (V,H,W), `dir6` (V,6,H,W), `appr` (V,3,H,W), `inst` (V,H,W)) at
    the points' pixels."""
    v, (r, c) = pointset["view"].astype(int), pointset["pix"].astype(int).T
    return {
        "score": np.asarray(labels["score"])[v, r, c].astype(np.float32),
        "dir6": np.asarray(labels["dir6"])[v, :, r, c].astype(np.float32),
        "appr": np.asarray(labels["appr"])[v, :, r, c].astype(np.float32),
        "inst": np.asarray(labels["inst"])[v, r, c].astype(np.int16),
    }
