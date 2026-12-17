"""R0 review: the recomputed dense maps of the episode starts as the module's `ViewMap`s, and their cells as 3D points
(numpy only; the module's own drawing and decoding code does the rest).

`maps/<task>_<seed>.npz` (written by `scripts/affordance/r0_recompute_maps.py`) holds the raw dense output of the
residual head of one episode start: score / confidence / selection logits (2, 16, 16), `dir` (2, 6, 16, 16), `appr`
(2, 3, 16, 16), `cdepth`, `offset` (2, 2, 16, 16) and the sensor depth per cell. `frames/<task>_<seed>.npz` holds the
views (rgb, depth, K, T in the heads' frame `s2_1_scene`).
"""

from __future__ import annotations

import numpy as np

from affordance_vla.affordance.heads.data import GRID_PATCH
from affordance_vla.affordance.heads.predict import cell_view_map
from affordance_vla.affordance.schema import Camera, ViewMap
from affordance_vla.viz.draw import cell_geometry

PATCH = GRID_PATCH["dense"]
CELL_KEYS = ("score", "dir", "appr", "cdepth", "offset", "conf")
HEAT_FLOOR = 0.05  # cells scoring less are not drawn as map points


def cameras_of(frames) -> list[Camera]:
    return [
        Camera(f"view{v}", frames["K"][v], frames["T"][v], frames["rgb"].shape[1:3]) for v in range(len(frames["K"]))
    ]


def view_maps(frames, maps) -> list[ViewMap]:
    """One `ViewMap` per view from the raw dense output (the maps the decoder read)."""
    cams = cameras_of(frames)
    return [
        cell_view_map(
            {k: np.asarray(maps[k][v], np.float32) for k in CELL_KEYS}, cams[v], maps["depth_cells"][v], PATCH
        )
        for v in range(len(cams))
    ]


def selection_probability(maps) -> np.ndarray:
    """The instruction's selection output as a probability (2, 16, 16)."""
    return 1.0 / (1.0 + np.exp(-np.asarray(maps["sel"], np.float64)))


def heat_points_world(
    frames, vms: list[ViewMap], view: int = 0, floor: float = HEAT_FLOOR
) -> tuple[np.ndarray, np.ndarray]:
    """The map's cells of one view as contact points in the world (N, 3) with their scores (N,), for the video overlay."""
    g = cell_geometry(vms[view], floor)
    world = g["p"] @ np.asarray(frames["s21_R"], float).T + np.asarray(frames["s21_t"], float)
    return world, g["score"]
