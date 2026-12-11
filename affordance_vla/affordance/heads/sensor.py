"""The sensor's visible-surface depth on a head's grid, from the depth image alone (numpy only; AFFO-60, S3-2).

S2-1 gave the decoder the labels' per-cell depth: the median depth of the cell's pixels *of the labelled instance*,
which needs instance ids a deployed system does not have. `sensor_depth_cells` is the version that needs none: the
median depth of the cell's pixels that have geometry (depth > 0), 0 where there are none. The residual-depth head
(`CellHead(residual=True)`) and the closed loop both use it, so training and deployment see the same number.
"""

from __future__ import annotations

import warnings

import numpy as np


def sensor_depth_cells(depth: np.ndarray, patch: int) -> np.ndarray:
    """(H, W) z-depth image (0 = no geometry) -> (H // patch, W // patch): the median of each cell's pixels with
    geometry, 0 for a cell without any."""
    h, w = depth.shape
    if h % patch or w % patch:
        raise ValueError(f"a depth image whose sides divide by {patch} is needed, got {depth.shape}")
    gh, gw = h // patch, w // patch
    blocks = np.moveaxis(depth.reshape(gh, patch, gw, patch), 1, 2).reshape(gh, gw, patch * patch)
    has = blocks > 0
    masked = np.where(has, blocks, np.nan)
    with warnings.catch_warnings():  # cells without geometry are all-NaN: their median is not wanted
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(masked, axis=-1)
    return np.where(has.any(-1), med, 0.0).astype(np.float32)
