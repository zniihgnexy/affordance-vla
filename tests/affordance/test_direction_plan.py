"""The plan of a direction variant carries the grasp's own direction (AFFO-90, S7-2)."""

from __future__ import annotations

import numpy as np
import pytest

from affordance_vla.affordance.direction_plan import PLAN_SOURCE, plan_with_grasp_direction
from affordance_vla.affordance.record import line_angle_deg


def label() -> dict:
    return {
        "closing": np.array([1.0, 0.0, 0.0]),
        "approach": np.array([0.0, 0.0, -1.0]),
        "contact": np.array([0.4, 0.1, 1.0]),
        "demo_closing_base": np.array([-0.6, -0.8, 0.0]),
        "demo_approach_base": np.array([0.0, 0.6, -0.8]),
    }


def test_the_plan_direction_is_the_grasps_and_the_map_values_are_kept() -> None:
    out = plan_with_grasp_direction(label())
    assert line_angle_deg(out["closing"], [0.6, 0.8, 0.0]) == pytest.approx(0.0, abs=1e-6)
    assert out["closing"][0] > 0  # the line's sign convention (first component positive)
    assert np.allclose(out["approach"], [0.0, 0.6, -0.8])
    assert np.allclose(out["template_closing"], [1.0, 0.0, 0.0]) and np.allclose(out["template_approach"], [0, 0, -1])
    assert str(out["plan_source"]) == PLAN_SOURCE


def test_the_contact_is_untouched_and_the_input_is_not_changed() -> None:
    inp = label()
    out = plan_with_grasp_direction(inp)
    assert np.allclose(out["contact"], inp["contact"])
    assert np.allclose(inp["closing"], [1.0, 0.0, 0.0]) and "template_closing" not in inp


def test_a_label_without_the_grasp_direction_is_refused() -> None:
    bad = label()
    del bad["demo_closing_base"]
    with pytest.raises(KeyError):
        plan_with_grasp_direction(bad)
