"""Layer 1/2 -> layer 3: decode the dense maps into `interaction_record/v1` candidates, deterministically.

No learning and no randomness: peaks of the score map, a refinement inside the peak's window, a read-out of the
direction field there, a lift to the base frame, a merge of the views. Every candidate carries a log entry (which cell
of which view, what score, which rule was used for each field), so a record can be traced back to the map.

Where each field of a candidate comes from (also written to `Record.provenance`):

  point p         layer 1 score (peak + score-weighted centre) + depth, lifted with the camera calibration; with the
                  optional `cdepth` layer (the contact's own depth along the view ray, which can be behind the
                  visible surface) that depth instead, the views averaged
  closing line l  layer 1 `dir2` read at the peak. 3D: two views -> the line where their back-projected planes meet;
                  one view (or planes too alike) -> the plane of the image line cut with the plane perpendicular to
                  the approach direction; with the optional `dir3d` layer: read directly
  approach a      depth: the surface normal at the peak, pointing into the surface, made perpendicular to l; with the
                  optional `appr3d` layer: read directly
  confidence      layer 1 score at the peak x coherence of the direction field in the window (x conf layer)
  width, hold_width, joint, axis u, point c, travel     NOT in the map: a template of the part kind (templates.py)
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import maximum_filter

from affordance_vla.affordance import geometry as geo
from affordance_vla.affordance.lift import lift_depth
from affordance_vla.affordance.record import canonical_line, unit
from affordance_vla.affordance.schema import BACKGROUND, IGNORE, ViewMap, sym6_top_line


@dataclass(frozen=True)
class DecodeConfig:
    peak_min: float = 0.30  # a cell is a peak only if its score is above this
    nms_cells: int = 6  # a peak suppresses lower cells within this many cells (Chebyshev)
    window_cells: int = 6  # the refinement window around a peak, radius in cells
    window_frac: float = 0.5  # only cells with score >= this fraction of the peak count in the refinement
    max_candidates: int = 4  # per view
    group_m: float = (
        0.06  # peaks of two views whose depth-lifted points are closer than this (same kind) are one candidate
    )
    merge_m: float = 0.03  # the largest gap between the two views' rays for a triangulation
    normal_radius_m: float = 0.05  # the surface normal is fitted to the points this close to the contact
    min_plane_deg: float = 15.0  # two views fix the 3D line only if their back-projected planes differ by this much
    use_3d_layers: bool = False  # read dir3d / appr3d if the maps have them, instead of the 2D + depth rules
    use_contact_depth: bool = False  # read cdepth if the maps have it, instead of the visible surface's depth

    @classmethod
    def for_patch(cls, patch: int, **kw) -> DecodeConfig:
        """Window sizes in cells for a map whose cells are `patch` pixels wide (1: pixels, 16: the encoder's)."""
        base = cls() if patch == 1 else cls(nms_cells=1, window_cells=1)
        return replace(base, **kw)


@dataclass
class ViewPeak:
    """One peak of one view, decoded; the building block of a candidate."""

    view: int
    cell: tuple[int, int]
    score: float
    inst: int
    kind: str
    p: np.ndarray  # (3,) base frame
    theta: float | None  # image angle of the closing line (read from dir2)
    coherence: float
    plane_n: np.ndarray | None  # back-projected plane of the image line, base frame
    normal: np.ndarray | None  # surface normal toward the camera, base frame
    line3d: np.ndarray | None  # from dir3d, if used
    approach3d: np.ndarray | None  # from appr3d, if used
    conf_layer: float
    ray: np.ndarray  # unit vector from the camera centre through the refined peak pixel, base frame
    cam_centre: np.ndarray  # the camera centre, base frame
    cdepth_used: bool = False  # p is lifted with the contact-depth layer, not with the depth map


def find_peaks(vm: ViewMap, cfg: DecodeConfig) -> list[tuple[int, int]]:
    """Cells that hold the largest score in their (2 nms + 1) neighbourhood, above `peak_min`, best first, at most
    `max_candidates`; ties are broken by the scan order, and a labelled-ignore cell is never a peak."""
    score = np.where(vm.inst != IGNORE, vm.score, 0.0)
    local = maximum_filter(score, size=2 * cfg.nms_cells + 1, mode="constant")
    cand = np.argwhere((score >= local) & (score >= cfg.peak_min))
    order = np.argsort(-score[cand[:, 0], cand[:, 1]], kind="stable")
    kept: list[tuple[int, int]] = []
    for r, c in cand[order]:
        if all(max(abs(r - r2), abs(c - c2)) > cfg.nms_cells for r2, c2 in kept):
            kept.append((int(r), int(c)))
        if len(kept) >= cfg.max_candidates:
            break
    return kept


def _cell_pixels(vm: ViewMap, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixel position (u, v) of cells: the cell centre, or the offset layer's position in the cell."""
    if vm.offset is not None:
        return cols * vm.patch + vm.offset[0][rows, cols], rows * vm.patch + vm.offset[1][rows, cols]
    return (cols + 0.5) * vm.patch, (rows + 0.5) * vm.patch


def decode_peak(
    vm: ViewMap, view: int, cell: tuple[int, int], cfg: DecodeConfig, full_points: np.ndarray
) -> ViewPeak | None:
    """Refine one peak and read the fields. `full_points` are all cells lifted (for the normal)."""
    h, w = vm.shape
    r0, c0 = cell
    r1, r2, c1, c2 = (
        max(0, r0 - cfg.window_cells),
        min(h, r0 + cfg.window_cells + 1),
        max(0, c0 - cfg.window_cells),
        min(w, c0 + cfg.window_cells + 1),
    )
    rows, cols = np.mgrid[r1:r2, c1:c2]
    rows, cols = rows.ravel(), cols.ravel()
    peak = float(vm.score[r0, c0])
    ok = (vm.inst[rows, cols] != IGNORE) & (vm.score[rows, cols] >= cfg.window_frac * peak) & (vm.depth[rows, cols] > 0)
    rows, cols = rows[ok], cols[ok]
    ids = vm.inst[rows, cols]
    if not (ids > BACKGROUND).any():
        return None  # a heat spot on no labelled instance is not a candidate
    wts = vm.score[rows, cols].astype(float)
    labels = np.unique(ids[ids > BACKGROUND])
    inst0 = int(labels[np.argmax([wts[ids == i].sum() for i in labels])])  # the instance with most of the heat
    u, v = _cell_pixels(vm, rows, cols)
    uc, vc = float((u * wts).sum() / wts.sum()), float((v * wts).sum() / wts.sum())  # score-weighted pixel centre
    on = ids == inst0  # the depth is that of the instance's own surface, not of the door behind a thin handle
    z = float((vm.depth[rows, cols][on] * wts[on]).sum() / wts[on].sum())
    z_contact = None
    if cfg.use_contact_depth and vm.cdepth is not None:
        has = vm.cdepth[rows, cols] > 0
        if has.any():
            z_contact = float((vm.cdepth[rows, cols][has] * wts[has]).sum() / wts[has].sum())
    rows, cols, wts = rows[on], cols[on], wts[on]
    K = np.asarray(vm.camera.K, float)
    ray = geo.unit(vm.camera.R @ np.array([(uc - K[0, 2]) / K[0, 0], (vc - K[1, 2]) / K[1, 1], 1.0]))
    to_z = np.linalg.norm([(uc - K[0, 2]) / K[0, 0], (vc - K[1, 2]) / K[1, 1], 1.0])  # ray length per unit z-depth
    p_surface = vm.camera.centre + ray * z * to_z
    p = p_surface if z_contact is None else vm.camera.centre + ray * z_contact * to_z
    d2 = vm.dir2[:, rows, cols]
    vec = (d2 * wts).sum(1) / wts.sum()
    coherence = float(np.linalg.norm(vec) / max(1e-9, (np.linalg.norm(d2, axis=0) * wts).sum() / wts.sum()))
    theta = float(0.5 * np.arctan2(vec[1], vec[0])) if np.linalg.norm(vec) > 1e-6 else None
    plane_n = geo.image_line_plane_normal(vm.camera, p, theta) if theta is not None else None
    # the surface normal: PCA of the lifted cells of the whole map within normal_radius_m of the visible surface point
    flat = full_points.reshape(-1, 3)
    cell_m = vm.patch * float(np.linalg.norm(p - vm.camera.centre)) / float(vm.camera.K[0, 0])  # a cell's width at p
    radius = max(cfg.normal_radius_m, 2.5 * cell_m)  # a patch grid needs a neighbourhood of a few cells
    near = np.isfinite(flat).all(1) & (np.linalg.norm(flat - p_surface, axis=1) <= radius)
    normal = geo.fit_normal(flat[near], vm.camera.centre)
    line3d = approach3d = None
    if cfg.use_3d_layers and vm.dir3d is not None:
        line3d = sym6_top_line((vm.dir3d[:, rows, cols] * wts).sum(1))
    if cfg.use_3d_layers and vm.appr3d is not None:
        approach3d = (vm.appr3d[:, rows, cols] * wts).sum(1)
    return ViewPeak(
        view,
        (r0, c0),
        peak,
        inst0,
        vm.kinds.get(inst0, "unknown"),
        p,
        theta,
        coherence,
        plane_n,
        normal,
        line3d,
        approach3d,
        float(vm.conf[rows, cols].mean()),
        ray,
        vm.camera.centre,
        z_contact is not None,
    )


def decode_view(vm: ViewMap, view: int, cfg: DecodeConfig) -> list[ViewPeak]:
    pts = lift_depth(vm.camera, vm.depth, vm.patch)
    out = [decode_peak(vm, view, cell, cfg, pts) for cell in find_peaks(vm, cfg)]
    return [p for p in out if p is not None]


@dataclass
class Candidate:
    """A decoded candidate: the fields that come from the maps, and the log of how."""

    kind: str
    inst: int
    point: np.ndarray
    approach: np.ndarray
    closing: np.ndarray
    confidence: float
    peaks: list[ViewPeak]
    rules: dict[str, str]


def _line_and_approach(peaks: list[ViewPeak], cfg: DecodeConfig) -> tuple[np.ndarray, np.ndarray, dict]:
    """The 3D closing line and the approach direction of a (merged) candidate, and the rule used for each."""
    best = max(peaks, key=lambda q: q.score * q.coherence)
    rules: dict[str, str] = {}
    if cfg.use_3d_layers and best.line3d is not None:
        line = np.asarray(canonical_line(best.line3d))
        rules["closing"] = "layer dir3d"
    else:
        line = None
        planes = [q.plane_n for q in sorted(peaks, key=lambda q: -q.score) if q.plane_n is not None]
        if len(planes) >= 2:
            line = geo.line_through_planes(planes[0], planes[1], cfg.min_plane_deg)
            if line is not None:
                rules["closing"] = "layer dir2 in 2 views: intersection of the back-projected planes"
        if line is None:
            n = best.normal
            if best.plane_n is None or n is None:
                raise ValueError("no direction or no surface normal at the peak")
            line = np.asarray(canonical_line(np.cross(best.plane_n, -n)))
            rules["closing"] = (
                "layer dir2 + depth normal: image-line plane cut with the plane perpendicular to the approach"
            )
    if cfg.use_3d_layers and best.approach3d is not None:
        a, rules["approach"] = geo.orthogonal_to(best.approach3d, line), "layer appr3d"
    elif best.normal is not None:
        a, rules["approach"] = (
            geo.orthogonal_to(-best.normal, line),
            "depth: surface normal into the surface, made perpendicular to l",
        )
    else:
        a, rules["approach"] = geo.orthogonal_to(best.ray, line), "fallback: the viewing ray (no surface normal)"
    return line, a, rules


def merge_views(peaks: list[ViewPeak], cfg: DecodeConfig) -> list[list[ViewPeak]]:
    """Group the peaks of different views that are one place: same kind, base-frame points closer than `group_m`,
    at most one peak per view in a group; greedy from the highest score."""
    groups: list[list[ViewPeak]] = []
    for q in sorted(peaks, key=lambda q: -q.score):
        for g in groups:
            if g[0].kind == q.kind and all(x.view != q.view for x in g) and np.linalg.norm(g[0].p - q.p) <= cfg.group_m:
                g.append(q)
                break
        else:
            groups.append([q])
    return groups


def triangulate(peaks: list[ViewPeak], max_gap_m: float) -> np.ndarray | None:
    """The point nearest to the two views' rays (midpoint of their closest points), or None if the rays pass further
    than `max_gap_m` from each other, are nearly parallel, or meet behind a camera."""
    if len(peaks) != 2:
        return None
    (c1, d1), (c2, d2) = ((q.cam_centre, q.ray) for q in peaks)
    b, w = d1 @ d2, c1 - c2
    den = 1 - b * b
    if den < 1e-3:
        return None
    s, t = (b * (d2 @ w) - (d1 @ w)) / den, ((d2 @ w) - b * (d1 @ w)) / den
    if s <= 0 or t <= 0:
        return None
    a1, a2 = c1 + s * d1, c2 + t * d2
    return (a1 + a2) / 2 if np.linalg.norm(a1 - a2) <= max_gap_m else None


def decode_maps(views: list[ViewMap], cfg: DecodeConfig | None = None) -> list[Candidate]:
    """All candidates of a set of views, best first (confidence), views merged in 3D. The point of a candidate seen in
    two views is the triangulation of the two peak rays; in one view, the peak's depth-lifted point."""
    cfg = cfg or DecodeConfig.for_patch(views[0].patch)
    peaks = [q for k, vm in enumerate(views) for q in decode_view(vm, k, cfg)]
    out = []
    for g in merge_views(peaks, cfg):
        w = np.array([q.score for q in g])
        p = (np.stack([q.p for q in g]) * w[:, None]).sum(0) / w.sum()
        by_depth = all(q.cdepth_used for q in g)  # every view has the contact's own depth: no triangulation needed
        tri = None if by_depth else triangulate(g, cfg.merge_m)
        if tri is not None:
            p = tri
        try:
            line, a, rules = _line_and_approach(g, cfg)
        except ValueError:
            continue
        rules["point"] = (
            "peak ray at the contact-depth layer (views averaged)"
            if by_depth
            else "triangulation of the two views' peak rays"
            if tri is not None
            else "peak ray at the depth map (one view)"
        )
        conf = float(max(q.score * q.coherence * q.conf_layer for q in g))
        out.append(Candidate(g[0].kind, g[0].inst, p, a, line, conf, g, rules))
    return sorted(out, key=lambda c: -c.confidence)[: cfg.max_candidates * 2]


def candidate_log(c: Candidate) -> dict:
    """The decode log of one candidate (JSON-ready): the peaks it was made from and the rules."""
    return {
        "kind": c.kind,
        "inst": int(c.inst),
        "rules": c.rules,
        "confidence": c.confidence,
        "peaks": [
            {
                "view": q.view,
                "cell": list(q.cell),
                "score": q.score,
                "coherence": q.coherence,
                "p": q.p.tolist(),
                "theta_deg": None if q.theta is None else float(np.degrees(q.theta)),
            }
            for q in c.peaks
        ],
    }


__all__ = ["DecodeConfig", "Candidate", "ViewPeak", "decode_maps", "find_peaks", "candidate_log", "unit", "IGNORE"]
