"""The views a map head is read from: what the S2-1 label frames hold for one state of the simulator (AFFO-60, S3-2).

Two third-person cameras at 224 px (RGB, metric depth with 0 where there is no geometry) and their poses in the heads'
frame (`camera_in_base`: rigid on the base body). Used by `scripts/rc365/s3_2_render_frames.py` (the episode starts the
map is read from) and by `PredictedPlanFeed` (a check, at the start of the closed-loop episode, that it sees the same
pixels). Needs the robocasa365 environment.
"""

from __future__ import annotations

import hashlib

import numpy as np

from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.rc365_afford_labels import FAR_M, camera_in_base

CAMERAS = ("robot0_agentview_left", "robot0_agentview_right")
SIZE = 224


def render_views(inner) -> dict:
    """rgb (2, 224, 224, 3) uint8, depth (2, 224, 224) float32 (0 = no geometry), K (2, 3, 3), T (2, 4, 4) (heads'
    frame)."""
    cams = [camera_in_base(inner, name, SIZE) for name in CAMERAS]
    views = [rc.render_view(inner, name, SIZE, depth=True, seg=True) for name in CAMERAS]
    depth = [np.where((v["geom"] >= 0) & (v["depth"] < FAR_M), v["depth"], 0.0).astype(np.float32) for v in views]
    return {
        "rgb": np.stack([v["rgb"] for v in views]),
        "depth": np.stack(depth),
        "K": np.stack([c.K for c in cams]).astype(np.float64),
        "T": np.stack([c.T_base_cam for c in cams]).astype(np.float64),
    }


def pixel_hash(rgb: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()).hexdigest()
