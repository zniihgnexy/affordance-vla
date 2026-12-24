"""Direction variants of a mug-handle grasp (AFFO-90, S7-2): pure geometry, no simulator."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from affordance_vla.affordance import category_cf as cf
from affordance_vla.affordance.record import line_angle_deg
from affordance_vla.sim import rc365_dir as rdir
from affordance_vla.sim import rc365_rim as rim

UP = np.array([0.0, 0.0, 1.0])


def demo_grasp() -> np.ndarray:
    """A side grasp: approach (z axis) horizontal towards -x tilted 38 deg down, closing line (x axis) along y."""
    approach = np.array([-np.cos(np.radians(38)), 0.0, -np.sin(np.radians(38))])
    closing = np.array([0.0, 1.0, 0.0])
    rot = np.stack([closing, np.cross(approach, closing), approach], axis=1)
    return cf.make_pose(rot, np.array([0.05, 0.0, 0.03]))


@pytest.mark.parametrize("kind", rdir.KINDS)
def test_the_contact_point_stays_where_it_is(kind: str) -> None:
    grasp = demo_grasp()
    turned, centre = rdir.turn_grasp(grasp, UP, kind, 45.0)
    here = (grasp @ np.append(rim.CENTRE_IN_SITE, 1.0))[:3]
    there = (turned @ np.append(rim.CENTRE_IN_SITE, 1.0))[:3]
    assert np.allclose(centre, here) and np.allclose(there, here)


def test_yaw_turns_the_closing_line_and_the_approach_about_the_vertical() -> None:
    grasp = demo_grasp()
    turned, _ = rdir.turn_grasp(grasp, UP, "yaw", 40.0)
    assert line_angle_deg(grasp[:3, 0], turned[:3, 0]) == pytest.approx(40.0)
    flat = lambda v: np.array([v[0], v[1], 0.0]) / np.linalg.norm(v[:2])  # noqa: E731
    cos = flat(grasp[:3, 2]) @ flat(turned[:3, 2])
    assert np.degrees(np.arccos(cos)) == pytest.approx(40.0)
    assert grasp[2, 2] == pytest.approx(turned[2, 2])  # the downward tilt is unchanged


def test_roll_keeps_the_approach_and_turns_the_closing_line_about_it() -> None:
    grasp = demo_grasp()
    turned, _ = rdir.turn_grasp(grasp, UP, "roll", -45.0)
    assert np.allclose(turned[:3, 2], grasp[:3, 2])
    assert line_angle_deg(grasp[:3, 0], turned[:3, 0]) == pytest.approx(45.0)
    tilt = np.sin(np.radians(45)) * np.cos(np.radians(38))  # the closing line leaves the horizontal by this much
    assert abs(turned[2, 0]) == pytest.approx(tilt)
    assert np.linalg.det(turned[:3, :3]) == pytest.approx(1.0)


def test_zero_degrees_is_the_demonstrated_grasp() -> None:
    grasp = demo_grasp()
    for kind in rdir.KINDS:
        assert np.allclose(rdir.turn_grasp(grasp, UP, kind, 0.0)[0], grasp)


def test_variant_names_are_parsed_and_checked() -> None:
    assert rdir.parse_variant("roll:-45") == ("roll", -45.0)
    assert rdir.parse_variant("yaw:0") == ("yaw", 0.0)
    for bad in ("pitch:10", "roll", "roll:"):
        with pytest.raises(ValueError):
            rdir.parse_variant(bad)


def scripted_source(n: int = 120, close: int = 100) -> SimpleNamespace:
    """A demonstration whose mug stays still: the hand travels from far away to the grasp at the closing step."""
    obj = np.stack([cf.make_pose(np.eye(3), np.array([1.0, 0.5, 0.9]))] * n)
    grasp = obj[0] @ demo_grasp()
    eef = np.stack([grasp] * n)
    for t in range(close):
        eef[t, :3, 3] = grasp[:3, 3] + np.array([0.0, 0.0, 0.3]) * (close - t) / close
    return SimpleNamespace(eef=eef, obj=obj, close=close, release=None)


@pytest.mark.parametrize("standoff", ["approach", "up"])
def test_the_pre_grasp_point_is_behind_the_hand_or_above_it(standoff: str) -> None:
    src = scripted_source()
    grasp = src.obj[src.close] @ demo_grasp()
    p = {"pre_height_m": 0.10, "blend_start": 70, "blend_len": 30, "descend_len": 25, "standoff": standoff}
    targets = rim.rim_targets(src, SimpleNamespace(pose=src.obj[src.close]), grasp, p)
    waiting = targets[src.close - 30]  # between the blend and the descent
    back = -grasp[:3, 2] if standoff == "approach" else UP
    assert np.allclose(waiting[:3, 3], grasp[:3, 3] + 0.10 * back)
    assert np.allclose(targets[src.close], grasp)  # arrives exactly on the grasp at the closing step


def test_default_standoff_is_the_rim_behaviour() -> None:
    src = scripted_source()
    grasp = src.obj[src.close] @ demo_grasp()
    p = {"pre_height_m": 0.10, "blend_start": 70, "blend_len": 30, "descend_len": 25}
    targets = rim.rim_targets(src, SimpleNamespace(pose=src.obj[src.close]), grasp, p)
    assert np.allclose(targets[src.close - 30][:3, 3], grasp[:3, 3] + [0.0, 0.0, 0.10])


def test_direction_errors_in_degrees() -> None:
    plan = {"closing": np.array([0.0, 1.0, 0.0]), "approach": np.array([0.0, 0.0, -1.0])}
    run = {"closing": [0.0, -np.cos(0.1), np.sin(0.1)], "approach": [0.0, 0.0, -1.0], "path": [0.0, 0.0, 0.0]}
    err = rdir.direction_errors(plan, run)
    assert err["closing_err_deg"] == pytest.approx(np.degrees(0.1))
    assert err["approach_err_deg"] == pytest.approx(0.0, abs=1e-6)
    assert np.isnan(err["path_err_deg"])
