"""The bundle check of S7-2 sees a stale plan and accepts a fixed one (AFFO-90)."""

from __future__ import annotations

import numpy as np
import pytest

from affordance_vla.affordance.direction_plan import COMMANDED_SOURCE
from affordance_vla.analysis.s7_2_bundle_check import line_angle_deg, plan_row, summary, vector_angle_deg

YAW_90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])  # base -> world
WORLD = {"closing": [0.8, -0.6, 0.0], "approach": [0.6, 0.0, -0.8]}


def bundle(closing=(-0.6, -0.8, 0.0), approach=(0.0, -0.6, -0.8), source=COMMANDED_SOURCE, keys=True) -> dict:
    label = {"closing": np.array(closing), "approach": np.array(approach), "plan_source": source}
    if keys:
        label |= {k: np.zeros(3) for k in ("event_closing", "event_approach", "template_closing", "template_approach")}
    return label


def test_the_angle_is_exact_near_zero() -> None:
    assert vector_angle_deg([1, 0, 0], [1, 1e-9, 0]) == pytest.approx(np.degrees(1e-9), rel=1e-6)
    assert line_angle_deg([1, 0, 0], [-1, 0, 1e-9]) == pytest.approx(np.degrees(1e-9), rel=1e-6)


def test_a_fixed_bundle_agrees_with_the_commanded_direction() -> None:
    row = plan_row(bundle(), bundle(), WORLD, YAW_90)
    assert row["closing_deg"] < 1e-6 and row["approach_deg"] < 1e-6
    assert row["table_closing_deg"] == 0.0 and row["plan_source"] == COMMANDED_SOURCE and row["has_event_keys"]
    assert summary([row])["passed"]


def test_a_bundle_with_the_event_hand_direction_fails() -> None:
    stale = bundle(closing=(-0.5, -0.8, 0.33), source="grasp_direction", keys=False)
    row = plan_row(stale, stale, WORLD, YAW_90)
    assert row["closing_deg"] > 5.0
    result = summary([row])
    assert not result["passed"] and result["plan_source"] == ["grasp_direction"]
    assert result["episodes_without_event_keys"] == 1


def test_a_table_that_differs_from_the_bundle_fails() -> None:
    table = bundle(closing=(-0.8, -0.6, 0.0))
    assert not summary([plan_row(bundle(), table, WORLD, YAW_90)])["passed"]


def test_a_length_mismatch_or_no_episode_fails() -> None:
    assert not summary([plan_row(bundle(), bundle(), WORLD, YAW_90)], length_mismatch=1)["passed"]
    assert not summary([])["passed"]
