"""Demo-independent geometry numbers of a category label (AFFO-63 round 2, numpy only)."""

import numpy as np
import pytest

from affordance_vla.affordance import category_geom as g


def bar(n: int = 600, half: float = 0.05, radius: float = 0.008, seed: int = 0) -> np.ndarray:
    """Surface points of a handle bar along x, centred at the origin."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-half, half, n)
    a = rng.uniform(0, 2 * np.pi, n)
    return np.stack([x, radius * np.cos(a), radius * np.sin(a)], 1)


def mug(seed: int = 0) -> np.ndarray:
    """A cylinder body (radius 4 cm, height 9 cm, z up) and a handle ring at +x (a bar loop in the xz plane)."""
    rng = np.random.default_rng(seed)
    a, z = rng.uniform(0, 2 * np.pi, 1500), rng.uniform(0, 0.09, 1500)
    body = np.stack([0.04 * np.cos(a), 0.04 * np.sin(a), z], 1)
    t = rng.uniform(0, 2 * np.pi, 600)
    ring = np.stack([0.075 + 0.03 * np.cos(t), 0.004 * rng.normal(size=600), 0.045 + 0.03 * np.sin(t)], 1)
    return np.vstack([body, ring])


def test_line_angle_is_sign_free_and_at_most_90():
    assert g.line_angle_deg([1, 0, 0], [-1, 0, 0]) == pytest.approx(0.0, abs=1e-6)
    assert g.line_angle_deg([1, 0, 0], [0, 1, 0]) == pytest.approx(90.0)
    assert g.line_angle_deg([1, 0, 0], [1, 1, 0]) == pytest.approx(45.0)


def test_principal_axis_of_a_bar_is_its_length_direction():
    assert abs(g.principal_axis(bar())[0]) > 0.999


def test_drawer_handle_label_on_the_bar_closing_across_it():
    pts = bar()
    on_surface = np.array([0.01, 0.0, 0.008])
    nums = g.part_numbers("drawer_handle", pts, None, on_surface, on_surface, [0, 1, 0])
    assert nums["on_part"] and nums["contact_to_surface_cm"] < 0.3
    assert nums["closing_vs_handle_axis_deg"] == pytest.approx(90.0, abs=2.0)


def test_drawer_label_off_the_handle_is_not_on_part():
    pts = bar()
    off = np.array([0.0, 0.0, 0.08])
    nums = g.part_numbers("drawer_handle", pts, None, off, off, [1, 0, 0])
    assert not nums["on_part"] and nums["contact_to_surface_cm"] > 5.0
    assert nums["closing_vs_handle_axis_deg"] == pytest.approx(0.0, abs=2.0)


def test_mug_label_on_the_handle_versus_on_the_body():
    pts, up = mug(), np.array([0, 0, 1.0])
    handle_pt = pts[np.argmax(pts[:, 0])]
    body_pt = np.array([-0.04, 0.0, 0.045])
    on_handle = g.part_numbers("mug_handle", pts, up, handle_pt, handle_pt, [0, 1, 0])
    on_body = g.part_numbers("mug_handle", pts, up, body_pt, body_pt, [0, 1, 0])
    assert on_handle["on_part"] and not on_body["on_part"]
    assert on_body["contact_to_surface_cm"] < 0.5  # on the surface, but not on the handle


def test_open_direction_sign_picks_the_end_with_room():
    assert g.open_direction_sign(0.0, 0.0, 0.3) == 1.0
    assert g.open_direction_sign(0.0, -0.3, 0.0) == -1.0


def test_motion_numbers_compare_direction_axis_and_sign():
    n = g.motion_numbers(np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0]), -1.0, 0.0, -0.3, 0.0)
    assert n["motion_vs_joint_deg"] == pytest.approx(0.0, abs=1e-6) and n["open_sign_ok"]
    n = g.motion_numbers(np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), 1.0, 0.0, -0.3, 0.0)
    assert n["motion_vs_joint_deg"] == pytest.approx(90.0) and not n["open_sign_ok"]


def knob(n: int = 600):
    """An (almost) isotropic blob: a knob, no long axis (CabinetHandle036 is 3.3 x 2.9 x 2.9 cm)."""
    rng = np.random.default_rng(0)
    pts = rng.normal(size=(n, 3))
    return 0.015 * pts / np.linalg.norm(pts, axis=1, keepdims=True)


def test_knob_has_no_long_axis_so_the_angle_is_undefined():
    pts = knob()
    point = pts[0]
    nums = g.part_numbers("drawer_handle", pts, None, point, point, [0, 1, 0])
    assert nums["closing_vs_handle_axis_deg"] is None
    assert nums["handle_axis_ratio"] < g.AXIS_RATIO_MIN
    assert "no long axis" in nums["closing_vs_handle_axis_note"]


def test_a_bar_has_a_long_axis_and_no_note():
    nums = g.axis_numbers(bar(), [0, 1, 0])
    assert nums["handle_axis_ratio"] > g.AXIS_RATIO_MIN
    assert nums["closing_vs_handle_axis_note"] is None
    assert nums["closing_vs_handle_axis_deg"] == pytest.approx(90.0, abs=2.0)
