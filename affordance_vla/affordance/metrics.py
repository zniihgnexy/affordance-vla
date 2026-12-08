"""Offline metrics of an affordance map and of the records decoded from it (AFFO-49 section 4). Pure numpy.

Conventions: errors are positive; `hit` rates use the thresholds in metres; angles are degrees; a closing line is
undirected (0..90), an approach direction or a signed joint axis is directed (0..180).
"""

from __future__ import annotations

import numpy as np

from affordance_vla.affordance import geometry as geo
from affordance_vla.affordance.lift import project
from affordance_vla.affordance.schema import Camera, ViewMap

HIT_THRESHOLDS_M = (0.01, 0.02, 0.03)


def contact_error_m(p_pred, p_true) -> float:
    """3D distance between the predicted and the true contact point (base frame, metres)."""
    return float(np.linalg.norm(np.asarray(p_pred, float) - np.asarray(p_true, float)))


def contact_hits(errors_m, thresholds=HIT_THRESHOLDS_M) -> dict[str, float]:
    """Fraction of errors within each threshold: {"hit@1cm": ..}. NaN errors (no candidate) count as misses."""
    e = np.asarray(errors_m, float)
    return {
        f"hit@{int(round(t * 100))}cm": float(np.mean(np.nan_to_num(e, nan=np.inf) <= t)) if len(e) else float("nan")
        for t in thresholds
    }


def pixel_error(camera: Camera, p_pred, p_true) -> float:
    """Distance in pixels between the projections of the two points (NaN if one is behind the camera)."""
    uv, _ = project(camera, np.stack([p_pred, p_true]))
    return float(np.linalg.norm(uv[0] - uv[1]))


def closing_error_deg(l_pred, l_true) -> float:
    return geo.line_angle_deg(l_pred, l_true)


def approach_error_deg(a_pred, a_true) -> float:
    return geo.angle_deg(a_pred, a_true)


def axis_signed_error_deg(u_pred, u_true) -> float:
    """Angle between the signed joint axes (the direction the part moves when it opens / the right-hand turn axis):
    0 is right, 90 is perpendicular, 180 is the right axis with the wrong sign."""
    return geo.angle_deg(u_pred, u_true)


def axis_offset_m(c_pred, u_true, c_true) -> float:
    """Distance of the predicted axis point from the true axis line."""
    return geo.axis_line_distance(c_pred, c_true, u_true)


def match(pred_points: np.ndarray, true_points: np.ndarray, tol_m: float) -> list[tuple[int, int]]:
    """Greedy one-to-one matching of predictions to truths by 3D distance (closest pairs first), within `tol_m`."""
    if len(pred_points) == 0 or len(true_points) == 0:
        return []
    d = np.linalg.norm(pred_points[:, None] - true_points[None], axis=-1)
    pairs = []
    for flat in np.argsort(d, axis=None):
        i, j = np.unravel_index(flat, d.shape)
        if d[i, j] > tol_m:
            break
        if all(i != a and j != b for a, b in pairs):
            pairs.append((int(i), int(j)))
    return pairs


def distinct_truths(
    true_points: np.ndarray, closing: np.ndarray | None = None, min_dist_m: float = 0.03, min_angle_deg: float = 20.0
) -> list[int]:
    """Indices of the truth candidates that count as different grasps: all of them are semantically equivalent (each one
    does the job), and a candidate is kept only if it is geometrically different from every kept one: its contact is at
    least `min_dist_m` away or (if closing lines are given) its closing line differs by `min_angle_deg`."""
    kept: list[int] = []
    for i in range(len(true_points)):
        same = False
        for j in kept:
            far = np.linalg.norm(true_points[i] - true_points[j]) >= min_dist_m
            turned = closing is not None and geo.line_angle_deg(closing[i], closing[j]) >= min_angle_deg
            same |= not (far or turned)
        if not same:
            kept.append(i)
    return kept


def multi_candidate_recall(
    pred_points, true_points, closing=None, tol_m: float = 0.02, min_dist_m: float = 0.03, min_angle_deg: float = 20.0
) -> float:
    """Of the distinct true grasps (see `distinct_truths`), the fraction with a predicted candidate within `tol_m`."""
    pred_points, true_points = (
        np.asarray(pred_points, float).reshape(-1, 3),
        np.asarray(true_points, float).reshape(-1, 3),
    )
    idx = distinct_truths(
        true_points, None if closing is None else np.asarray(closing, float), min_dist_m, min_angle_deg
    )
    if not idx:
        return float("nan")
    found = {j for _, j in match(pred_points, true_points[idx], tol_m)}
    return len(found) / len(idx)


def target_selected(top_inst: int | None, target_inst: int) -> bool:
    """Did the highest-confidence candidate land on the instance the instruction names?"""
    return top_inst is not None and int(top_inst) == int(target_inst)


def depth_errors(pred: ViewMap, truth: ViewMap, mask: np.ndarray | None = None) -> dict:
    """Depth error (m) and 3D error (m, same ray: |dz| scaled by the ray length) on cells that have a true depth, inside
    `mask` (default: all non-ignored cells). Maps must be on the same grid."""
    from affordance_vla.affordance.lift import lift_depth

    use = (truth.depth > 0) & truth.valid & (pred.depth > 0)
    if mask is not None:
        use &= mask
    if not use.any():
        return {"n": 0, "depth_median_m": None, "depth_p90_m": None, "point_median_m": None, "point_p90_m": None}
    dz = np.abs(pred.depth - truth.depth)[use]
    p3 = np.linalg.norm(
        lift_depth(pred.camera, pred.depth, pred.patch) - lift_depth(truth.camera, truth.depth, truth.patch), axis=-1
    )[use]
    return {
        "n": int(use.sum()),
        "depth_median_m": float(np.median(dz)),
        "depth_p90_m": float(np.percentile(dz, 90)),
        "point_median_m": float(np.median(p3)),
        "point_p90_m": float(np.percentile(p3, 90)),
    }


def calibration(confidence, correct, bins: int = 10) -> dict:
    """Does confidence predict being right? `correct` is 0/1 (e.g. a hit within 2 cm). Returns the expected calibration
    error, the mean confidence and accuracy, and the rank correlation between confidence and correctness (NaN if
    one of them is constant). Needs at least 2 samples."""
    c, y = np.asarray(confidence, float), np.asarray(correct, float)
    if len(c) < 2:
        return {"n": int(len(c)), "ece": None, "mean_conf": None, "accuracy": None, "rank_corr": None}
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.digitize(c, edges[1:-1]), 0, bins - 1)
    ece = sum(
        abs(c[which == b].mean() - y[which == b].mean()) * (which == b).mean()
        for b in range(bins)
        if (which == b).any()
    )
    rank = float("nan")
    if np.ptp(c) > 1e-9 and np.ptp(y) > 1e-9:
        from scipy.stats import rankdata

        rank = float(np.corrcoef(rankdata(c), rankdata(y))[0, 1])
    return {
        "n": int(len(c)),
        "ece": float(ece),
        "mean_conf": float(c.mean()),
        "accuracy": float(y.mean()),
        "rank_corr": rank,
    }
