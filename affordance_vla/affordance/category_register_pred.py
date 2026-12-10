"""Route B, the prediction (AFFO-71, S5-2; numpy and scipy): a fitted mug -> the category frame -> the label.

`register_frame` builds the category frame of `plan.category_frame` (vertical axis up, origin at the centre of the base,
radius and height scaled to 1, +x towards the handle) from a `category_register.BodyFit` and the handle's azimuth; the
`FrameCalibration` says how the observed body radius and height relate to the ones the category frame is defined by
(the median distance of all surface points, the extent of the whole surface). `read_label` carries the S4-1 category map
(`category_map.carry`, the same function that labels a full instance) to the OBSERVED points, takes the peak region by
the rule of `category.select_target` and writes `interaction_record/v1` with source `pred:category_reg`.

Candidate choice without any simulator information (`choose`): every cluster that fits a mug body is scored by the
registered rule (`ChoiceConfig`); the best one is registered; with no handle visible nothing is guessed
(`status: handle_not_visible`).
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np
from scipy.spatial import cKDTree

from affordance_vla.affordance import category as cat
from affordance_vla.affordance.category_map import carry, window_by_robot
from affordance_vla.affordance.category_register import (
    BodyFit,
    RegisterConfig,
    above_table,
    clusters,
    fit_body,
    handle_azimuth,
    table_height,
)
from affordance_vla.affordance.record import Part, Record
from affordance_vla.plan.category_frame import CategoryFrame
from affordance_vla.sim.object_surface import Surface

SOURCE = "pred:category_reg"


@dataclass(frozen=True)
class FrameCalibration:
    radius_ratio: float = 0.99  # category radius (median surface distance) / fitted wall radius (dev frames, median)
    height_ratio: float = 1.0  # category height (extent of the whole surface) / observed height
    origin_dz_m: float = -0.002  # base centre above the counter

    @classmethod
    def from_dict(cls, d: dict) -> FrameCalibration:
        return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})


@dataclass(frozen=True)
class ReadConfig:
    """Where on the observed points the label is read. The truth's peak always lies on the handle (S4-1), but an
    observed body wall point can outscore it (the ring copies of the body grasps), so only the handle region of the
    category frame competes: `x > handle_x_min` (category units, `handle_align.HANDLE_X0`) and
    `|y| < handle_y_abs`. With fewer than `min_points` observed points there, the handle is not visible and nothing
    is guessed."""

    handle_x_min: float = 1.05
    handle_y_abs: float = 0.6
    min_points: int = 5

    @classmethod
    def from_dict(cls, d: dict) -> ReadConfig:
        return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})


class HandleNotVisible(ValueError):
    pass


@dataclass(frozen=True)
class ChoiceConfig:
    """How B-geo picks the cluster to register (registered in `configs/affordance/s5_register.yaml`)."""

    w_inliers: float = 1.0  # share of wall points on the fitted circle
    w_rms: float = 1.0  # penalty: rms of the inliers over `circle_tol_m`
    w_handle: float = 1.0  # bonus: a handle is visible
    max_extent_m: float = 0.22  # a mug with its handle fits in this horizontal extent
    min_inlier_share: float = 0.35

    @classmethod
    def from_dict(cls, d: dict) -> ChoiceConfig:
        return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})


@dataclass(frozen=True)
class Candidate:
    points: np.ndarray
    fit: BodyFit
    handle: tuple[float, int] | None  # (azimuth, number of handle points) or None
    score: float
    extent_m: float


def register_frame(fit: BodyFit, azimuth: float, cal: FrameCalibration) -> CategoryFrame:
    x = np.array([np.cos(azimuth), np.sin(azimuth), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    origin = np.array([fit.centre[0], fit.centre[1], fit.z_bottom + cal.origin_dz_m])
    scale = np.array([1 / (fit.radius * cal.radius_ratio)] * 2 + [1 / (fit.height * cal.height_ratio)])
    return CategoryFrame(origin, np.stack([x, np.cross(up, x), up]), scale)


def read_label(
    model: cat.CategoryModel, points: np.ndarray, frame: CategoryFrame, meta: dict, rd: ReadConfig = ReadConfig()
) -> Record:
    """The record of the observed `points` (base frame) registered by `frame` (see the module doc); raises
    `HandleNotVisible` when fewer than `rd.min_points` observed points lie in the handle region."""
    if model._tree is None:
        model._tree = cKDTree(model.field.points)
    surface = Surface(points, np.zeros_like(points))
    carried = carry(model.field, frame, surface, tree=model._tree)
    carried = window_by_robot(carried, frame, np.zeros(3), True)  # the robot base is the origin of the base frame
    in_cat = frame.point_to_category(points)
    handle = (in_cat[:, 0] > rd.handle_x_min) & (np.abs(in_cat[:, 1]) < rd.handle_y_abs)
    keep = handle & (carried.score > 0)
    if keep.sum() < rd.min_points:
        raise HandleNotVisible(f"{int(keep.sum())} scored points in the handle region")
    target = cat.select_target(model, replace(carried, score=np.where(handle, carried.score, 0.0)))
    eye, zero = np.eye(3), np.zeros(3)
    geom = cat.InstanceGeometry("mug_cluster", surface, eye, zero, eye, zero, np.array([0.0, 0.0, 1.0]), "")
    rec = cat.to_record(model, target, geom, "object:mug", None, meta)
    for g in rec.grasps:
        g.kind = SOURCE
    rec.part = Part(rec.part.id, rec.part.role, "base", "estimate", float(meta.get("fit_inlier_share", 0.0)), "")
    rec.provenance = {k: SOURCE for k in ("point", "closing", "approach")} | {
        "width": f"{model.source}: median over the source grasps",
        "hold_width": f"{model.source}: median",
    }
    rec.meta["label_source"] = SOURCE
    return rec


def _candidate(points: np.ndarray, z_table: float, rc: RegisterConfig, cc: ChoiceConfig) -> Candidate | None:
    fit = fit_body(points, z_table, rc)
    if fit is None or not rc.height_m[0] <= fit.height <= rc.height_m[1]:
        return None
    extent = float(np.ptp(points[:, :2], axis=0).max())
    handle = handle_azimuth(points, fit, rc)
    score = (
        cc.w_inliers * fit.inlier_share - cc.w_rms * fit.rms_m / rc.circle_tol_m + cc.w_handle * (handle is not None)
    )
    if extent > cc.max_extent_m or fit.inlier_share < cc.min_inlier_share:
        return None
    return Candidate(points, fit, handle, float(score), extent)


def single_candidate(points: np.ndarray, z_table: float, rc: RegisterConfig) -> Candidate | None:
    """The cloud of ONE known instance as a candidate (the upper-bound mode, where the target is given)."""
    fit = fit_body(points, z_table, rc)
    if fit is None:
        return None
    return Candidate(points, fit, handle_azimuth(points, fit, rc), 0.0, float(np.ptp(points[:, :2], axis=0).max()))


def candidates(points: np.ndarray, rc: RegisterConfig, cc: ChoiceConfig) -> tuple[list[Candidate], float | None]:
    """Every cluster above the counter that fits a mug body, best first, and the counter's height."""
    z_table = table_height(points, rc)
    if z_table is None:
        return [], None
    above = above_table(points, z_table, rc)
    found = [_candidate(above[g], z_table, rc, cc) for g in clusters(above, rc)]
    return sorted((c for c in found if c is not None), key=lambda c: -c.score), z_table


def predict(
    model: cat.CategoryModel,
    points: np.ndarray,
    rc: RegisterConfig,
    cc: ChoiceConfig,
    cal: FrameCalibration,
    meta: dict | None = None,
    rd: ReadConfig = ReadConfig(),
) -> dict:
    """B-geo on a cloud: `{"record": Record dict or None, "status": ..., "info": {...}}` (the prediction-file layout of
    `s5_bench.py`)."""
    cands, z_table = candidates(points, rc, cc)
    info = {"n_points": int(len(points)), "z_table": z_table, "n_candidates": len(cands)}
    if not cands:
        return {"record": None, "status": "no_target", "info": info}
    return register_candidate(model, cands[0], cal, meta, info, rd)


def register_candidate(
    model, cand: Candidate, cal: FrameCalibration, meta: dict | None, info: dict, rd: ReadConfig = ReadConfig()
) -> dict:
    fit = cand.fit
    info = info | {
        "centre_xy": fit.centre.tolist(),
        "radius_m": fit.radius,
        "height_m": fit.height,
        "inlier_share": fit.inlier_share,
        "rms_m": fit.rms_m,
        "extent_m": cand.extent_m,
        "handle_points": None if cand.handle is None else cand.handle[1],
        "azimuth_rad": None if cand.handle is None else cand.handle[0],
    }
    if cand.handle is None:
        return {"record": None, "status": "handle_not_visible", "info": info}
    frame = register_frame(fit, cand.handle[0], cal)
    try:
        rec = read_label(model, cand.points, frame, {**(meta or {}), "fit_inlier_share": fit.inlier_share}, rd)
    except HandleNotVisible as e:
        return {"record": None, "status": "handle_not_visible", "info": info | {"reason": str(e)}}
    return {"record": rec.to_dict(), "status": "ok", "info": info}
