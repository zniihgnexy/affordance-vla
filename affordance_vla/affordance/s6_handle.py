"""Where is the handle of a mug, and how far from it is a point? (AFFO-82, S6-1; numpy only.)

The truth of the S5 benchmark reads a category map at the place a fitted frame says the handle is. This module finds
the handle **without** that frame, from the mug's own surface points, so the two can be compared:

1. the body axis: a vertical line through the centre of a circle fitted (algebraic, trimmed in narrowing rounds) to the
   points at 25-75 % of the height that lie near the median radius; the handle points are outliers of that circle;
2. a first handle azimuth from the mid-height points that lie outside the circle, then the body radius `r(h)` per height
   bin from the points on the **far side** of the mug (more than `SECTOR_DEG` from that azimuth), so a handle or a
   flared foot on the handle side does not enter the profile;
3. handle points: within `HANDLE_SECTOR_DEG` of the first azimuth and more than `EXCESS_REL * r(h) + EXCESS_ABS_M`
   outside the body radius at their height; the handle azimuth is their direction, weighted by how far out they are.

Everything is in the mug's body frame, with the azimuth measured about `up` from `ref_x` (the old frame's x axis, so an
azimuth of 0 means "where the old frame puts the handle"). Distances in metres, angles in degrees.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_BINS = 40
MID_LOW, MID_HIGH = 0.25, 0.75  # share of the height whose points give the circle
EXCESS_REL, EXCESS_ABS_M = 0.10, 0.004
WALL_MIN = 0.75  # points nearer the axis than this x the mid-body radius are not wall points
TRIM_SCHEDULE = (0.20, 0.12, 0.08, 0.05, 0.04, 0.04)  # share of the radius kept round the fitted circle, per round
MIN_HANDLE_POINTS = 30
SECTOR_PASSES, SECTOR_DEG = 2, 60.0  # circle refits / radius profile that leave out +-60 degrees round the handle
HANDLE_SECTOR_DEG = 90.0  # handle points lie within this angle of the handle direction
NARROW_DEG, NARROW_SHARE = 30.0, 0.6  # a height bin is handle only if this share of its outside points is within +-30 deg
# (a flared foot or a rim lip is outside the body at every azimuth; it is not the handle)


def unit(v: np.ndarray) -> np.ndarray:
    return np.asarray(v, float) / np.linalg.norm(v)


def basis(up: np.ndarray, ref_x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(e1, e2, up): e1 = `ref_x` without its `up` component, e2 = up x e1."""
    up = unit(up)
    e1 = unit(np.asarray(ref_x, float) - (np.asarray(ref_x, float) @ up) * up)
    return e1, np.cross(up, e1), up


def wrap_deg(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


@dataclass(frozen=True)
class MugFit:
    """The body axis and the handle of one mug, from its surface points."""

    centre2d: np.ndarray  # (2,) axis position in the (e1, e2) plane
    low: float  # lowest height (along up)
    span: float  # height of the mug
    edges: np.ndarray  # (N_BINS + 1,) height bin edges
    radius_bins: np.ndarray  # (N_BINS,) body radius per bin
    e1: np.ndarray
    e2: np.ndarray
    up: np.ndarray
    handle_azimuth_deg: float  # NaN when no handle was found
    n_handle: int
    bins_ok: np.ndarray | None = None  # (N_BINS,) height bins that hold handle points (narrow in azimuth)

    def coords(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(height above the base, distance from the axis, azimuth in degrees) of body-frame points."""
        p = np.atleast_2d(points)
        h = p @ self.up - self.low
        xy = np.stack([p @ self.e1, p @ self.e2], axis=1) - self.centre2d
        return h, np.linalg.norm(xy, axis=1), np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))

    def radius_at(self, h: np.ndarray) -> np.ndarray:
        """Body radius at heights `h` (above the base)."""
        k = np.clip(np.searchsorted(self.edges, h, side="right") - 1, 0, N_BINS - 1)
        return self.radius_bins[k]

    def handle_mask(self, points: np.ndarray) -> np.ndarray:
        h, d, az = self.coords(points)
        outside = d > self.radius_at(h) * (1 + EXCESS_REL) + EXCESS_ABS_M
        k = np.clip(np.searchsorted(self.edges, h, side="right") - 1, 0, N_BINS - 1)
        return outside & (np.abs(wrap_deg(az - self.handle_azimuth_deg)) <= HANDLE_SECTOR_DEG) & self.bins_ok[k]


def _circle_centre(xy: np.ndarray) -> np.ndarray:
    """Algebraic (Kasa) circle fit: centre of the circle through `xy` in the least-squares sense."""
    a = np.c_[2 * xy, np.ones(len(xy))]
    sol, *_ = np.linalg.lstsq(a, (xy**2).sum(1), rcond=None)
    return sol[:2]


def _mean_azimuth(ang_deg: np.ndarray, weight: np.ndarray) -> float:
    a = np.radians(ang_deg)
    return float(np.degrees(np.arctan2((weight * np.sin(a)).sum(), (weight * np.cos(a)).sum())))


def _first_azimuth(xy, d, centre, mid) -> float:
    """The direction of the mid-height points that lie clearly outside the circle (NaN if there are none)."""
    r = np.median(d[mid])
    out = mid & (d > r * (1 + EXCESS_REL) + EXCESS_ABS_M)
    if out.sum() < MIN_HANDLE_POINTS:
        return float("nan")
    ang = np.degrees(np.arctan2(xy[out, 1] - centre[1], xy[out, 0] - centre[0]))
    return _mean_azimuth(ang, d[out] - r)


def fit_mug(points: np.ndarray, up: np.ndarray, ref_x: np.ndarray) -> MugFit:
    """Fit the body axis and the handle of a mug from body-frame surface points (use the dense sample)."""
    e1, e2, up = basis(up, ref_x)
    p = np.asarray(points, float)
    height = p @ up
    low, span = float(height.min()), float(height.max() - height.min())
    h = height - low
    xy = np.stack([p @ e1, p @ e2], axis=1)
    mid = (h >= MID_LOW * span) & (h <= MID_HIGH * span)
    centre = _circle_centre(xy[mid])  # first guess, pulled towards the handle
    keep = mid
    for trim in TRIM_SCHEDULE:  # a narrowing band round the fitted circle: wall points only
        d = np.linalg.norm(xy - centre, axis=1)
        keep = mid & (np.abs(d - np.median(d[keep])) <= trim * np.median(d[keep]))
        centre = _circle_centre(xy[keep])
    d = np.linalg.norm(xy - centre, axis=1)
    az0 = _first_azimuth(xy, d, centre, mid)
    angle = np.degrees(np.arctan2(xy[:, 1] - centre[1], xy[:, 0] - centre[0]))
    if np.isfinite(az0):
        for _ in range(SECTOR_PASSES):  # leave the handle's side out: the wall behind it still bends the circle
            away = np.abs(wrap_deg(angle - az0)) > SECTOR_DEG
            sel = mid & away
            sel &= np.abs(d - np.median(d[sel])) <= TRIM_SCHEDULE[-1] * np.median(d[sel])
            centre = _circle_centre(xy[sel])
            d = np.linalg.norm(xy - centre, axis=1)
            angle = np.degrees(np.arctan2(xy[:, 1] - centre[1], xy[:, 0] - centre[0]))
            az0 = _first_azimuth(xy, d, centre, mid)
            if not np.isfinite(az0):
                break
    edges = np.linspace(0.0, span, N_BINS + 1)
    k = np.clip(np.searchsorted(edges, h, side="right") - 1, 0, N_BINS - 1)
    far = np.ones(len(p), bool) if not np.isfinite(az0) else np.abs(wrap_deg(angle - az0)) > SECTOR_DEG
    wall = far & (d >= WALL_MIN * np.median(d[mid]))  # the base disc and the inside of the rim are not the wall
    radius = np.array([np.median(d[(k == b) & wall]) if ((k == b) & wall).any() else np.nan for b in range(N_BINS)])
    radius = np.where(np.isfinite(radius), radius, np.nanmedian(radius))
    az = float("nan")
    handle = np.zeros(len(p), bool)
    bins_ok = np.zeros(N_BINS, bool)
    if np.isfinite(az0):
        outside = (d > radius[k] * (1 + EXCESS_REL) + EXCESS_ABS_M) & (np.abs(wrap_deg(angle - az0)) <= HANDLE_SECTOR_DEG)
        near = np.abs(wrap_deg(angle - az0)) <= NARROW_DEG
        for b in range(N_BINS):
            n_out = int((outside & (k == b)).sum())
            bins_ok[b] = n_out > 0 and (outside & near & (k == b)).sum() >= NARROW_SHARE * n_out
        handle = outside & bins_ok[k]
        if handle.sum() >= MIN_HANDLE_POINTS:
            az = _mean_azimuth(angle[handle], d[handle] - radius[k][handle])
    return MugFit(centre, low, span, edges, radius, e1, e2, up, az, int(handle.sum()) if np.isfinite(az) else 0, bins_ok)


def point_metrics(fit: MugFit, dense: np.ndarray, point: np.ndarray) -> dict:
    """The numbers of one contact point against one mug: distance to the nearest handle point (cm), to the body circle
    (cm, positive outside it), the azimuth of the point and its difference from the handle's (degrees), its height share."""
    from scipy.spatial import cKDTree

    handle = np.asarray(dense)[fit.handle_mask(dense)]
    h, d, az = (float(v[0]) for v in fit.coords(point))
    to_handle = float(cKDTree(handle).query(np.asarray(point, float))[0]) if len(handle) else float("nan")
    return {
        "to_handle_cm": 100.0 * to_handle,
        "to_body_circle_cm": 100.0 * (d - float(fit.radius_at(np.array([h]))[0])),
        "point_azimuth_deg": az,
        "azimuth_diff_deg": float(wrap_deg(az - fit.handle_azimuth_deg)),
        "height_share": h / fit.span,
        "n_handle": fit.n_handle,
    }
