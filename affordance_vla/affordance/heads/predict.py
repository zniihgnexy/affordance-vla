"""Head outputs -> the module's layers -> decoded candidates. The decoder is the module's (`decode_maps`), unchanged.

A cell head's output becomes one `ViewMap` per view on the head's grid: score = sigmoid of the score logit, `dir3d` =
the
predicted symmetric matrix, `appr3d` the normalised approach, `cdepth` the contact depth, `offset` the position in the
cell, `conf` = sigmoid of the confidence logit. The map has no instance ids (a head does not name what it sees): the
decoder gets one id for every cell with a measured depth. The visible-surface depth map is the sensor's (RGB-D
input): the
decoder uses it only to know where a depth exists; the contact's own depth along the ray is the head's.

A regression head has no map: its record is painted as a pixel-resolution map (one blob per view at the predicted
contact,
with the predicted direction, approach and depth) and goes through the same decoder, so every head ends in
`decode_maps`.
"""

from __future__ import annotations

import numpy as np

from affordance_vla.affordance import geometry as geo
from affordance_vla.affordance.decode import Candidate, DecodeConfig, decode_maps
from affordance_vla.affordance.labels import Target, paint_view
from affordance_vla.affordance.lift import lift_depth
from affordance_vla.affordance.record import unit
from affordance_vla.affordance.schema import SYM6, Camera, ViewMap

KIND = "affordance"  # the single id the decoder sees (heads predict no category)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def top_lines(sym6: np.ndarray) -> np.ndarray:
    """Unit line (the top eigenvector of the symmetric matrix) of every cell: (6, H, W) -> (H, W, 3)."""
    mat = np.zeros(sym6.shape[1:] + (3, 3), np.float64)
    for k, (i, j) in enumerate(SYM6):
        mat[..., i, j] = mat[..., j, i] = sym6[k]
    return np.linalg.eigh(mat)[1][..., :, -1]


def line_image_angles(camera: Camera, points: np.ndarray, lines: np.ndarray) -> np.ndarray:
    """Image angle atan2(dv, du) of a different 3D line at each of `points` (H, W, 3): `geometry.image_angle_of_line`
    for
    one line per cell. NaN where a line points along the view ray."""
    K = np.asarray(camera.K, float)
    cam = (points - camera.centre) @ camera.R
    lc = lines @ camera.R  # R^T l, per cell
    x, y, z = cam[..., 0], cam[..., 1], cam[..., 2]
    du = K[0, 0] * (lc[..., 0] * z - x * lc[..., 2]) / z**2
    dv = K[1, 1] * (lc[..., 1] * z - y * lc[..., 2]) / z**2
    return np.where(np.hypot(du, dv) > 1e-9, np.arctan2(dv, du), np.nan)


def cell_view_map(out: dict, camera: Camera, depth: np.ndarray, patch: int) -> ViewMap:
    """One view of a `CellHead`'s output (numpy, no batch axis: score (g, g), dir (6, g, g), ...), on `depth` (g, g)."""
    dir3d = out["dir"].astype(np.float64)
    appr = out["appr"].astype(np.float64)
    appr = appr / np.maximum(np.linalg.norm(appr, axis=0, keepdims=True), 1e-9)
    pts = lift_depth(camera, depth, patch)
    theta = line_image_angles(camera, np.where(np.isfinite(pts), pts, 1.0), top_lines(dir3d))
    dir2 = np.stack([np.cos(2 * theta), np.sin(2 * theta)])
    dir2 = np.where(np.isfinite(dir2), dir2, 0.0)
    inst = np.where(depth > 0, 1, 0).astype(np.int32)
    return ViewMap(
        camera,
        _sigmoid(out["score"]).astype(np.float32),
        dir2.astype(np.float32),
        depth.astype(np.float32),
        inst,
        _sigmoid(out["conf"]).astype(np.float32),
        {1: KIND},
        patch,
        dir3d.astype(np.float32),
        appr.astype(np.float32),
        (out["offset"] * patch).astype(np.float32),
        out["cdepth"].astype(np.float32),
    )


def decode_cells(views: list[ViewMap], **kw) -> list[Candidate]:
    cfg = DecodeConfig.for_patch(views[0].patch, use_3d_layers=True, use_contact_depth=True, **kw)
    return decode_maps(views, cfg)


def selection_scores(cands: list[Candidate], sel_logit: np.ndarray) -> np.ndarray:
    """The instruction's score of each candidate: the largest `sel` probability over the cells of its peaks.
    `sel_logit` (V, g, g) on the same grid as the candidates' cells."""
    return np.array([max(_sigmoid(sel_logit[q.view][q.cell]) for q in c.peaks) for c in cands], float)


def regression_view_maps(pred: dict, cameras: list[Camera], depths: list[np.ndarray]) -> list[ViewMap]:
    """The pixel-resolution maps of a regression head's record, per view, painted where the predicted contact
    projects."""
    line = unit(top_lines(np.asarray(pred["dir"], float).reshape(6, 1, 1))[0, 0])
    approach = geo.orthogonal_to(np.asarray(pred["appr"], float), line)
    target = Target(1, KIND, np.asarray(pred["point"], float), line, approach)
    maps = []
    for cam, depth in zip(cameras, depths):
        inst = np.where(depth > 0, 1, 0).astype(np.int32)
        vm = paint_view(cam, depth, inst, [target], True, "ray", True, False)
        vm.conf = np.where(depth > 0, float(_sigmoid(np.asarray(pred["conf"]))), 0.0).astype(np.float32)
        maps.append(vm)
    return maps


def decode_regression(pred: dict, cameras: list[Camera], depths: list[np.ndarray]) -> list[Candidate]:
    return decode_cells(regression_view_maps(pred, cameras, depths))


def decode_head_frame(
    head: str,
    out: dict,
    cameras: list[Camera],
    patch: int,
    depth_cell: np.ndarray,
    depth_px: list[np.ndarray] | None = None,
) -> tuple[list[Candidate], np.ndarray, list[ViewMap]]:
    """Candidates, the instruction's score of each, and the maps that were decoded, for one frame of one head.

    `out`: that frame's raw outputs (cell heads: score (V, g, g), dir (V, 6, g, g), appr, cdepth, offset (V, 2, g,
    g), conf,
    sel; regression: point, dir, appr, visible, conf). `depth_cell` (V, g, g) the sensor depth at the head's grid; the
    regression head paints at pixel resolution and needs `depth_px` (V, H, W)."""
    if head == "regression":
        maps = regression_view_maps(out, cameras, depth_px)
        cands = decode_cells(maps)
        return cands, np.ones(len(cands)), maps
    maps = [
        cell_view_map(
            {k: np.asarray(out[k][v], np.float32) for k in ("score", "dir", "appr", "cdepth", "offset", "conf")},
            cameras[v],
            depth_cell[v],
            patch,
        )
        for v in range(len(cameras))
    ]
    cands = decode_cells(maps)
    return cands, selection_scores(cands, np.asarray(out["sel"], np.float32)), maps
