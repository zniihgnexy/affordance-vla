"""The plan as a map on the two agent-view images (AFFO-55, S2-2 route M): a Gaussian at the contact's projection.

The VLM sees every 224 x 224 image as a GRID x GRID grid of visual tokens (Qwen3-VL upsamples the picture to
256 x 256, 16 px patches, 2 x 2 merged: 8 x 8 tokens, 28 px of the 224 picture each; checked with the real processor in
`tests/rc365/test_plan_map.py`). `plan_map_grids` evaluates, per agent-view camera, the Gaussian of the pixel distance
between the projected contact and each token's centre. The projection is route D's (`rc365_plan_draw.project`,
the fixed camera poses in the robot base frame), so no simulator and no depth is needed: the plan vector and the
gripper position are enough. A plan that is none (all zeros) gives all-zero maps. numpy and PIL only.
"""
from __future__ import annotations

import numpy as np

from affordance_vla.plan.rc365_plan import plan_contact
from affordance_vla.sim.rc365_plan_draw import DRAWN_CAMERAS, project

GRID = 8  # visual tokens per image side
IMAGE_SIZE = 224  # the loader's image size (`obs_image_size`)
SIGMA_PX = 14.0  # width of the Gaussian in picture pixels: half a token


def cell_centres(grid: int = GRID, size: int = IMAGE_SIZE) -> np.ndarray:
    """(grid * grid, 2) pixel centres (x, y) of the tokens, row-major as the VLM orders them."""
    step = size / grid
    ys, xs = np.mgrid[0:grid, 0:grid]
    return np.stack([(xs.ravel() + 0.5) * step, (ys.ravel() + 0.5) * step], axis=1)


def plan_map_grids(plan: np.ndarray, gripper: np.ndarray, cameras: dict, grid: int = GRID,
                   size: int = IMAGE_SIZE, sigma_px: float = SIGMA_PX) -> np.ndarray:
    """(len(DRAWN_CAMERAS), grid * grid) float32 maps in [0, 1]; zeros when the plan is none or off the picture."""
    maps = np.zeros((len(DRAWN_CAMERAS), grid * grid), dtype=np.float32)
    contact = plan_contact(np.asarray(plan, dtype=np.float32), np.asarray(gripper, dtype=float))
    if contact is None:
        return maps
    centres = cell_centres(grid, size)
    for view, name in enumerate(DRAWN_CAMERAS):
        (u, v), = project(cameras[name], contact, size)
        if np.isfinite([u, v]).all():
            distance2 = ((centres - np.array([u, v])) ** 2).sum(axis=1)
            maps[view] = np.exp(-0.5 * distance2 / sigma_px**2)
    return maps
