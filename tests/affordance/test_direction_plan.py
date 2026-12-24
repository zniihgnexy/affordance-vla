"""The plan of a direction variant carries the commanded grasp's direction (AFFO-90, S7-2)."""

from __future__ import annotations

import numpy as np
import pytest

from affordance_vla.affordance.direction_plan import COMMANDED_SOURCE, plan_from_commanded
from affordance_vla.affordance.record import line_angle_deg

YAW_90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # base turned 90 deg about z, base -> world


def label() -> dict:
    return {
        "closing": np.array([1.0, 0.0, 0.0]),
        "approach": np.array([0.0, 0.0, -1.0]),
        "contact": np.array([0.4, 0.1, 1.0]),
        "demo_closing_base": np.array([0.0, 1.0, 0.0]),
        "demo_approach_base": np.array([0.0, 0.6, -0.8]),
    }


def test_the_plan_is_the_commanded_direction_in_the_base_frame() -> None:
    out = plan_from_commanded(label(), YAW_90, [0.8, -0.6, 0.0], [0.6, 0.0, -0.8])
    # world (0.8, -0.6, 0) seen from a base turned by 90 deg about z: (-0.6, -0.8, 0), line sign: first component > 0
    assert line_angle_deg(out["closing"], [0.6, 0.8, 0.0]) == pytest.approx(0.0, abs=1e-6)
    assert out["closing"][0] > 0
    assert np.allclose(out["approach"], [0.0, -0.6, -0.8])
    assert np.allclose(out["demo_closing_base"], [-0.6, -0.8, 0.0])
    assert str(out["plan_source"]) == COMMANDED_SOURCE


def test_the_map_values_and_the_event_hand_values_are_kept() -> None:
    out = plan_from_commanded(label(), YAW_90, [0.8, -0.6, 0.0], [0.6, 0.0, -0.8])
    assert np.allclose(out["template_closing"], [1.0, 0.0, 0.0]) and np.allclose(out["template_approach"], [0, 0, -1])
    assert np.allclose(out["event_closing"], [0.0, 1.0, 0.0]) and np.allclose(out["event_approach"], [0.0, 0.6, -0.8])


def test_applying_it_twice_changes_nothing_and_the_input_is_untouched() -> None:
    inp = label()
    once = plan_from_commanded(inp, YAW_90, [0.8, -0.6, 0.0], [0.6, 0.0, -0.8])
    twice = plan_from_commanded(once, YAW_90, [0.8, -0.6, 0.0], [0.6, 0.0, -0.8])
    for key in ("closing", "approach", "template_closing", "event_closing", "contact"):
        assert np.allclose(once[key], twice[key])
    assert np.allclose(inp["closing"], [1.0, 0.0, 0.0]) and "template_closing" not in inp


def test_a_label_without_the_event_direction_is_refused() -> None:
    bad = label()
    del bad["demo_closing_base"]
    with pytest.raises(KeyError):
        plan_from_commanded(bad, np.eye(3), [1.0, 0.0, 0.0], [0.0, 0.0, -1.0])
