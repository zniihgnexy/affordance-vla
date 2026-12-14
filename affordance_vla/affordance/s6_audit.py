"""Measure a contact point of a mug frame against the mug's handle (AFFO-82, S6-1; numpy only; used by the S6-1 scripts)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from affordance_vla.affordance.s6_handle import MugFit, fit_mug, point_metrics, wrap_deg
from affordance_vla.plan.category_frame import fit_frame


def load(path: Path | str) -> dict:
    """A geometry dump (`sim/s6_geom_dump.py`) as a dict of arrays."""
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def to_body(g: dict, point_base: np.ndarray) -> np.ndarray:
    """A robot-base-frame point in the mug's body frame."""
    return g["rot"].T @ (np.asarray(g["base_rot"]) @ np.asarray(point_base, float) + g["base_pos"] - g["pos"])


def mug_fit(g: dict) -> MugFit:
    """The handle fit of a dumped frame, azimuth measured from the old category frame's x axis."""
    frame = fit_frame(g["surface_points"], g["up"])
    return fit_mug(g["dense_points"], g["up"], frame.rotation[0])


def audit_point(g: dict, fit: MugFit, point_base: np.ndarray) -> dict:
    """The numbers of one contact point (robot base frame) of a dumped frame (see `s6_handle.point_metrics`)."""
    frame = fit_frame(g["surface_points"], g["up"])
    return {
        "handle_azimuth_deg": fit.handle_azimuth_deg,
        "old_frame_axis_error_deg": float(abs(wrap_deg(fit.handle_azimuth_deg))),  # azimuth 0 = the old frame's x axis
        "frame_origin_vs_axis_cm": 100.0 * float(fit.coords(frame.origin)[1][0]),
        "height_cm": 100.0 * fit.span,
        "body_radius_cm": 100.0 * float(np.median(fit.radius_bins)),
        **point_metrics(fit, g["dense_points"], to_body(g, point_base)),
    }
