"""The plan of a direction variant carries the commanded grasp's direction (AFFO-90, S7-2)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from affordance_vla.affordance.direction_plan import COMMANDED_SOURCE, check_commanded_plans, plan_from_commanded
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


def write_label(root, name: str, **arrays) -> Path:
    path = root / name / "labels_moved" / "category_event.npz"
    path.parent.mkdir(parents=True)
    np.savez_compressed(path, **arrays)
    return path


def test_labels_with_the_commanded_plan_pass_the_assembly_check(tmp_path) -> None:
    good = write_label(tmp_path, "a", plan_source=COMMANDED_SOURCE)
    check_commanded_plans([good])


def test_labels_written_before_the_plan_fix_stop_the_assembly(tmp_path) -> None:
    good = write_label(tmp_path, "a", plan_source=COMMANDED_SOURCE)
    old = write_label(tmp_path, "b", plan_source="grasp_direction")
    none = write_label(tmp_path, "c", closing=np.zeros(3))
    with pytest.raises(RuntimeError, match="--replan"):
        check_commanded_plans([good, old, none])
    with pytest.raises(RuntimeError, match="2 labels"):
        check_commanded_plans([good, old, none])


def test_replanning_makes_a_stale_label_pass(tmp_path) -> None:
    stale = dict(label(), plan_source="grasp_direction")
    path = write_label(tmp_path, "a", **stale)
    with pytest.raises(RuntimeError):
        check_commanded_plans([path])
    fixed = plan_from_commanded(stale, YAW_90, [0.8, -0.6, 0.0], [0.6, 0.0, -0.8])
    np.savez_compressed(path, **fixed)
    check_commanded_plans([path])
