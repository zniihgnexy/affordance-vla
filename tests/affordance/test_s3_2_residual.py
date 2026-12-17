"""AFFO-60 (S3-2): the residual-depth dense head and the sensor's depth per cell."""

import numpy as np
import pytest
import torch

from affordance_vla.affordance.heads.layers import build_head
from affordance_vla.affordance.heads.sensor import sensor_depth_cells


def test_sensor_depth_is_the_median_of_the_pixels_with_geometry():
    depth = np.zeros((4, 4), np.float32)
    depth[:2, :2] = [[1.0, 3.0], [2.0, 0.0]]  # cell (0, 0): 0 is no geometry, median of 1, 3, 2
    depth[2:, 2:] = 5.0
    cells = sensor_depth_cells(depth, 2)
    assert cells.shape == (2, 2)
    assert cells[0, 0] == 2.0 and cells[1, 1] == 5.0
    assert cells[0, 1] == 0.0 and cells[1, 0] == 0.0  # no geometry at all: 0


def test_sensor_depth_needs_a_divisible_image():
    with pytest.raises(ValueError):
        sensor_depth_cells(np.ones((5, 4), np.float32), 2)


def _inputs(grid=4, in_dim=8):
    torch.manual_seed(0)
    return torch.randn(2, 2, grid * grid, in_dim), torch.randn(2, 5), torch.rand(2, 2, grid, grid) + 0.5


def test_residual_head_adds_its_output_to_the_sensor_depth():
    feats, text, depth = _inputs()
    plain = build_head("dense", 8, 4, 5, dim=16)
    res = build_head("dense", 8, 4, 5, dim=16, residual=True)
    res.load_state_dict(plain.state_dict())  # same weights: the two differ only in what the depth output means
    plain.eval(), res.eval()
    a, b = plain(feats, text), res(feats, text, depth)
    assert torch.allclose(a["cdepth"] - 1.0, b["cdepth"] - depth, atol=1e-6)
    for key in a:
        if key != "cdepth":
            assert torch.equal(a[key], b[key])


def test_default_head_ignores_the_depth_argument_and_residual_head_requires_it():
    feats, text, depth = _inputs()
    plain = build_head("dense", 8, 4, 5, dim=16).eval()
    assert torch.equal(plain(feats, text)["cdepth"], plain(feats, text, depth)["cdepth"])
    with pytest.raises(ValueError):
        build_head("dense", 8, 4, 5, dim=16, residual=True)(feats, text)
