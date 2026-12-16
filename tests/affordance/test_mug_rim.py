"""The rim template of a mug (AFFO-81): defined by geometry alone, carried to mugs of other shapes (numpy, no
simulator)."""

from __future__ import annotations

import numpy as np
import pytest

from affordance_vla.affordance import mug_rim as rim
from affordance_vla.plan.category_frame import fit_frame

UP = np.array([0.0, 0.0, 1.0])


def synthetic_mug(radius: float, height: float, handle_azimuth: float, seed: int = 0) -> np.ndarray:
    """Wall (outer and inner skin), a closed base and a handle blob beyond the wall at `handle_azimuth`, in a body
    frame with z up."""
    rng = np.random.default_rng(seed)
    a, z = rng.uniform(0, 2 * np.pi, 6000), rng.uniform(0, height, 6000)
    skin = np.where(rng.random(6000) < 0.5, radius, radius - 0.004)
    wall = np.stack([skin * np.cos(a), skin * np.sin(a), z], axis=1)
    base = np.stack([*(rng.uniform(-1, 1, (2, 400)) * radius * 0.7), np.zeros(400)], axis=1)
    h = rng.normal(0, 0.004, (600, 3)) + np.array([np.cos(handle_azimuth), np.sin(handle_azimuth), 0]) * (
        radius + 0.035
    )
    h[:, 2] = rng.uniform(0.3 * height, 0.8 * height, 600)
    return np.concatenate([wall, base, h])


def test_ring_score_is_zero_near_the_handle_and_one_opposite() -> None:
    assert rim.ring_score(np.radians([0.0, 30.0, 45.0])).tolist() == [0.0, 0.0, 0.0]
    assert rim.ring_score(np.pi) == pytest.approx(1.0)
    ring = rim.ring_score(np.radians(np.arange(46, 181)))
    assert np.all(np.diff(ring) > 0)  # the farther from the handle, the higher
    assert rim.ring_score(np.radians(100)) == pytest.approx(rim.ring_score(np.radians(-100)))


def test_template_is_a_unit_ring_with_radial_closing_and_downward_approach() -> None:
    t = rim.rim_template()
    assert t.points.shape == (rim.RING_POINTS, 3) and t.score.max() == pytest.approx(1.0)
    assert np.allclose(np.linalg.norm(t.points[:, :2], axis=1), rim.RIM_R) and np.allclose(t.points[:, 2], rim.RIM_Z)
    assert np.allclose(t.closing[:, :2], t.points[:, :2]) and np.allclose(t.closing[:, 2], 0.0)  # radial
    assert np.allclose(t.approach, [0.0, 0.0, -1.0])


@pytest.mark.parametrize("scale", [(1.0, 1.0, 1.0), (0.8, 0.8, 1.3), (1.25, 1.25, 0.75)])
def test_the_same_template_lands_on_the_wall_top_opposite_the_handle_of_every_shape(
    scale: tuple[float, float, float],
) -> None:
    radius, height = 0.04 * scale[0], 0.095 * scale[2]
    pts = synthetic_mug(radius, height, handle_azimuth=0.6)
    frame = fit_frame(pts, UP)
    g = rim.rim_grasp(pts, frame, UP)
    centre_xy = frame.origin[:2]
    assert g["contact"][2] == pytest.approx(
        height, abs=0.15 * rim.MAX_DISTANCE * height + 0.004
    )  # on the top of the wall
    assert np.linalg.norm(g["contact"][:2] - centre_xy) == pytest.approx(radius, rel=0.15)
    away = g["contact"][:2] - centre_xy
    handle_dir = np.array([np.cos(0.6), np.sin(0.6)])
    assert away @ handle_dir / np.linalg.norm(away) < -0.9  # opposite the handle
    assert g["centre"][2] == pytest.approx(g["contact"][2] - rim.DEPTH_M)
    assert np.allclose(g["approach"], -UP) and abs(g["closing"] @ UP) < 1e-9
    assert np.linalg.norm(g["closing"]) == pytest.approx(1.0)
    assert g["closing"][:2] @ away > 0  # radial, pointing out of the cup


def test_gripper_frame_has_closing_as_x_and_approach_as_z() -> None:
    closing, approach = np.array([0.6, 0.8, 0.0]), np.array([0.0, 0.0, -1.0])
    r = rim.gripper_frame(closing, approach)
    assert np.allclose(r.T @ r, np.eye(3)) and np.linalg.det(r) == pytest.approx(1.0)
    assert np.allclose(r[:, 0], closing) and np.allclose(r[:, 2], approach)
