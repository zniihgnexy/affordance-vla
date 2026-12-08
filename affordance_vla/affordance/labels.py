"""Dense map labels from ground truth: paint a `ViewMap` from rendered geometry and a list of labelled targets.

Simulator-agnostic: the adapter (outside this package) renders depth and an instance image and supplies the targets;
this module only does the geometry. The label definition (one possible choice, written down so it can be changed):

- score, mode "ray" (default): exp(-d^2 / 2 s^2) on every non-ignored pixel, d the pixel distance to the projection of
  the contact point, s = sigma_m x focal / depth of the contact (sigma_m is a physical width). This is a heatmap in the
  image, as an image head would learn it, not clipped to the instance (a thin handle would otherwise bias the peak
  inward); the contact point may be on a side the camera cannot see (the far side of a handle), and two views still
  fix it by triangulation. The instance id says which part a cell belongs to; the direction fields are painted wherever
  the score is above 1e-3. Mode "surface": d is the 3D distance of the
  pixel's surface point to the contact point (the map can only mark visible surface). 0 on every other labelled pixel;
  several targets: the maximum.
- dir2: on the target's pixels, (cos 2t, sin 2t) of the image angle at that pixel of the 3D closing line (perspective is
  included: the same 3D line has a different image angle at different pixels); 0 elsewhere.
- inst: the ids the adapter gives (target ids >= 1; IGNORE for anything the adapter knows may be interactable but has
  no label; BACKGROUND for the rest).
- conf: 1 on labelled cells (a label is certain), 0 on IGNORE.
- optional: dir3d (l l^T on the target's pixels) and appr3d (the approach direction on the target's pixels), and cdepth
  (the camera z-depth of the target's contact point on those same pixels: the contact itself, which can be behind the
  surface the camera sees, not the depth map).
- several targets: where heat overlaps, every field follows the target with the larger score. `require_pixels`: a target
  with no pixel in a view is not painted in that view (it is not seen there).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from affordance_vla.affordance import geometry as geo
from affordance_vla.affordance.lift import lift_depth, pixel_grid, project
from affordance_vla.affordance.record import unit
from affordance_vla.affordance.schema import BACKGROUND, IGNORE, Camera, ViewMap, sym6


@dataclass(frozen=True)
class Target:
    """One labelled place to act: instance id and kind, contact point, closing line and approach in the base frame."""

    inst: int
    kind: str
    point: np.ndarray
    closing: np.ndarray
    approach: np.ndarray
    sigma_m: float = 0.02
    source: str = "demo"  # where the adapter got the target: "demo" (the demonstration) or "template" (the kind's)


MIN_FIELD_SCORE = 1e-3  # ray mode: direction fields are painted where the score is above this


def paint_view(
    camera: Camera,
    depth: np.ndarray,
    inst: np.ndarray,
    targets: list[Target],
    with_3d: bool = False,
    mode: str = "ray",
    with_cdepth: bool = False,
    require_pixels: bool = False,
) -> ViewMap:
    """The pixel-resolution map of one view. `inst` (H, W) holds the ids; pixels with depth <= 0 get no score."""
    h, w = depth.shape
    pts = lift_depth(camera, depth)
    score = np.zeros((h, w), np.float32)
    dir2 = np.zeros((2, h, w), np.float32)
    dir3d = np.zeros((6, h, w), np.float32) if with_3d else None
    appr3d = np.zeros((3, h, w), np.float32) if with_3d else None
    cdepth = np.zeros((h, w), np.float32) if with_cdepth else None
    for t in targets:
        seen = (inst != IGNORE) & (depth > 0)
        on = (inst == t.inst) & (depth > 0)
        if require_pixels and not on.any():
            continue
        if mode == "surface":
            s = np.exp(-0.5 * np.where(on, ((pts - np.asarray(t.point)) ** 2).sum(-1), np.inf) / t.sigma_m**2)
        elif mode == "ray":
            uv, z = project(camera, t.point)
            if not (np.isfinite(uv).all() and z[0] > 0):
                continue
            u, v = pixel_grid(h, w)
            sigma_px = t.sigma_m * float(camera.K[0, 0]) / float(z[0])
            s = np.exp(-0.5 * np.where(seen, (u - uv[0, 0]) ** 2 + (v - uv[0, 1]) ** 2, np.inf) / sigma_px**2)
            on = seen & (s > MIN_FIELD_SCORE)  # the fields are defined wherever the heatmap is
        else:
            raise ValueError(f"mode must be 'ray' or 'surface', got {mode!r}")
        better = on & (s >= score)
        score = np.where(better, s, score).astype(np.float32)
        theta = geo.image_angle_of_line(camera, np.where(np.isfinite(pts), pts, 1.0), t.closing)
        good = better & np.isfinite(theta)
        dir2[0] = np.where(good, np.cos(2 * theta), dir2[0])
        dir2[1] = np.where(good, np.sin(2 * theta), dir2[1])
        if with_3d:
            for k in range(6):
                dir3d[k] = np.where(better, sym6(unit(t.closing))[k], dir3d[k])
            for k in range(3):
                appr3d[k] = np.where(better, unit(t.approach)[k], appr3d[k])
        if with_cdepth:
            _, zc = project(camera, t.point)
            cdepth = np.where(better, np.float32(zc[0]), cdepth).astype(np.float32)
    conf = np.where(inst != IGNORE, 1.0, 0.0).astype(np.float32)
    kinds = {t.inst: t.kind for t in targets}
    return ViewMap(
        camera,
        score,
        dir2,
        np.where(depth > 0, depth, 0.0).astype(np.float32),
        inst.astype(np.int32),
        conf,
        kinds,
        1,
        dir3d,
        appr3d,
        None,
        cdepth,
    )


def patchify(vm: ViewMap, patch: int = 16, with_offset: bool = False) -> ViewMap:
    """The same map on a grid of `patch` x `patch` pixel cells, as a dense head on the encoder's patch grid would give:

    score = max in the cell; dir2 = score-weighted mean; depth = median depth of the cell's pixels of its instance;
    inst = the most frequent labelled id of the cell if any pixel has one, else IGNORE if over half the cell is ignore,
    else BACKGROUND; conf = mean; with_offset: the score-weighted centroid of the cell in pixels (sub-cell position)."""
    h, w = vm.shape
    if vm.patch != 1 or h % patch or w % patch:
        raise ValueError(
            f"a pixel-resolution map whose sides divide by {patch} is needed, got {vm.shape}, patch {vm.patch}"
        )
    gh, gw = h // patch, w // patch

    def blocks(a):  # (..., H, W) -> (..., gh, gw, patch*patch)
        a = a.reshape(*a.shape[:-2], gh, patch, gw, patch)
        return np.moveaxis(a, -3, -2).reshape(*a.shape[:-4], gh, gw, patch * patch)

    sb, ib, db, cb = blocks(vm.score), blocks(vm.inst), blocks(vm.depth), blocks(vm.conf)
    score = sb.max(-1)
    wt = sb / np.maximum(sb.sum(-1, keepdims=True), 1e-9)
    dir2 = (blocks(vm.dir2) * wt[None]).sum(-1)
    inst = np.full((gh, gw), BACKGROUND, np.int32)
    depth = np.zeros((gh, gw), np.float32)
    for r in range(gh):
        for c in range(gw):
            ids = ib[r, c]
            lab = ids[ids >= 1]
            if len(lab):
                vals, counts = np.unique(lab, return_counts=True)
                inst[r, c] = vals[np.argmax(counts)]
            elif (ids == IGNORE).mean() > 0.5:
                inst[r, c] = IGNORE
            same = (ids == inst[r, c]) & (db[r, c] > 0)
            use = same if same.any() else db[r, c] > 0
            depth[r, c] = np.median(db[r, c][use]) if use.any() else 0.0
    off = None
    if with_offset:
        v, u = np.mgrid[0:patch, 0:patch]
        off = np.stack([(wt * u.reshape(-1)).sum(-1), (wt * v.reshape(-1)).sum(-1)]).astype(np.float32)
        off = np.where(sb.sum(-1)[None] > 0, off, patch / 2).astype(np.float32)
    d3 = None if vm.dir3d is None else (blocks(vm.dir3d) * wt[None]).sum(-1).astype(np.float32)
    a3 = None if vm.appr3d is None else (blocks(vm.appr3d) * wt[None]).sum(-1).astype(np.float32)
    cd = None if vm.cdepth is None else (blocks(vm.cdepth) * wt).sum(-1).astype(np.float32)
    return ViewMap(
        vm.camera,
        score.astype(np.float32),
        dir2.astype(np.float32),
        depth,
        inst,
        cb.mean(-1).astype(np.float32),
        vm.kinds,
        patch,
        d3,
        a3,
        off,
        cd,
    )
