"""S6-1 (AFFO-82): the handle finder on a synthetic mug (cylinder body plus a half-torus handle at a known azimuth)."""

import numpy as np
import pytest

from affordance_vla.affordance.s6_handle import fit_mug, point_metrics, wrap_deg

UP = np.array([0.0, 0.0, 1.0])
R_BODY, HEIGHT = 0.04, 0.10


def synthetic_mug(handle_deg: float, n: int = 20000, seed: int = 0) -> np.ndarray:
    """Body: side and base of a cylinder (radius 4 cm, height 10 cm, axis through (0.01, -0.02)); handle: a half-torus
    in the vertical plane through the axis at azimuth `handle_deg`, reaching 3 cm out, between 3 and 8 cm height."""
    rng = np.random.default_rng(seed)
    centre = np.array([0.01, -0.02])
    th, z = rng.uniform(0, 2 * np.pi, n), rng.uniform(0, HEIGHT, n)
    side = np.c_[centre[0] + R_BODY * np.cos(th), centre[1] + R_BODY * np.sin(th), z]
    rr, tb = R_BODY * np.sqrt(rng.uniform(0, 1, n // 4)), rng.uniform(0, 2 * np.pi, n // 4)
    base = np.c_[centre[0] + rr * np.cos(tb), centre[1] + rr * np.sin(tb), np.zeros(n // 4)]
    t, ring = rng.uniform(-np.pi / 2, np.pi / 2, n // 4), rng.uniform(0, 2 * np.pi, n // 4)
    # torus centre line: a half circle of radius 2.5 cm centred at (R_BODY, 0.055) in the (radial, z) plane; tube radius 5 mm
    radial = R_BODY + 0.025 * np.cos(t) + 0.005 * np.cos(ring) * np.cos(t)
    zz = 0.055 + 0.025 * np.sin(t) + 0.005 * np.cos(ring) * np.sin(t)
    lateral = 0.005 * np.sin(ring)
    a = np.radians(handle_deg)
    hx = centre[0] + radial * np.cos(a) - lateral * np.sin(a)
    hy = centre[1] + radial * np.sin(a) + lateral * np.cos(a)
    return np.vstack([side, base, np.c_[hx, hy, zz]])


@pytest.mark.parametrize("handle_deg", [0.0, 35.0, -120.0, 170.0])
def test_handle_azimuth_is_found_from_the_points_alone(handle_deg):
    pts = synthetic_mug(handle_deg)
    fit = fit_mug(pts, UP, np.array([1.0, 0.0, 0.0]))
    assert abs(wrap_deg(fit.handle_azimuth_deg - handle_deg)) < 5.0
    assert fit.n_handle > 100


def test_the_azimuth_is_measured_from_the_reference_axis():
    pts = synthetic_mug(90.0)
    fit = fit_mug(pts, UP, np.array([0.0, 1.0, 0.0]))  # reference axis along +y: the handle is at azimuth 0
    assert abs(wrap_deg(fit.handle_azimuth_deg)) < 3.0


def test_a_point_on_the_handle_and_a_point_on_the_body():
    pts = synthetic_mug(0.0)
    fit = fit_mug(pts, UP, np.array([1.0, 0.0, 0.0]))
    on_handle = np.array([0.01 + R_BODY + 0.03, -0.02, 0.055])  # outer edge of the handle loop
    on_body = np.array([0.01 + R_BODY * np.cos(np.radians(50)), -0.02 + R_BODY * np.sin(np.radians(50)), 0.055])
    h = point_metrics(fit, pts, on_handle)
    b = point_metrics(fit, pts, on_body)
    assert h["to_handle_cm"] < 0.6 and abs(h["azimuth_diff_deg"]) < 5
    assert b["to_handle_cm"] > 1.5 and abs(b["to_body_circle_cm"]) < 0.2
    assert abs(b["azimuth_diff_deg"] - 50.0) < 4.0


def test_a_mug_without_a_handle_has_no_azimuth():
    rng = np.random.default_rng(1)
    th, z = rng.uniform(0, 2 * np.pi, 5000), rng.uniform(0, HEIGHT, 5000)
    pts = np.c_[R_BODY * np.cos(th), R_BODY * np.sin(th), z]
    assert np.isnan(fit_mug(pts, UP, np.array([1.0, 0, 0])).handle_azimuth_deg)
