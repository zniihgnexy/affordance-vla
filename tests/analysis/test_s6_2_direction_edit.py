"""AFFO-83 (S6-2): the direction edits change approach and closing and nothing else."""
import numpy as np
import pytest

from affordance_vla.analysis import direction_edit as de
from affordance_vla.plan.rc365_plan import PLAN_DIM, SLICES, canonical_line, no_plan, quat_to_mat


def a_plan() -> np.ndarray:
    rng = np.random.default_rng(3)
    plan = rng.normal(size=PLAN_DIM).astype(np.float32)
    plan[SLICES["approach"]] = np.array([0.6, 0.0, -0.8])
    plan[SLICES["closing"]] = canonical_line(np.array([0.2, 0.9, 0.1]))
    return plan


def yaw(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def test_wrong_turns_both_fields_by_90_degrees_and_nothing_else():
    plan = a_plan()
    for rot in (np.eye(3), yaw(37.0)):
        new = de.edit_plan(plan, "wrong", rot)
        assert de.unchanged_outside(plan, new)
        assert de.turned_deg(plan, new, "approach") == pytest.approx(
            np.rad2deg(np.arccos(np.clip(plan[6:9] @ new[6:9], -1, 1))), abs=1e-3)
        assert not np.allclose(new[SLICES["approach"]], plan[SLICES["approach"]])
        assert np.linalg.norm(new[SLICES["approach"]]) == pytest.approx(1.0, abs=1e-5)
        assert np.linalg.norm(new[SLICES["closing"]]) == pytest.approx(1.0, abs=1e-5)


def test_wrong_is_a_world_vertical_turn_for_a_yawed_base():
    plan = a_plan()
    rot = yaw(37.0)
    new = de.edit_plan(plan, "wrong", rot)
    world_before, world_after = rot @ plan[6:9], rot @ new[6:9]
    assert world_after[2] == pytest.approx(world_before[2], abs=1e-5)            # the vertical part is untouched
    horizontal = (world_before[:2] @ world_after[:2]) / (np.linalg.norm(world_before[:2]) * np.linalg.norm(world_after[:2]))
    assert horizontal == pytest.approx(0.0, abs=1e-5)                             # 90 degrees in the horizontal plane


def test_wrong_closing_stays_a_canonical_line():
    new = de.edit_plan(a_plan(), "wrong", yaw(10.0))
    line = new[SLICES["closing"]]
    assert np.array_equal(line, canonical_line(line).astype(np.float32)) or np.allclose(line, canonical_line(line), atol=1e-6)


def test_none_zeroes_exactly_approach_and_closing():
    plan = a_plan()
    new = de.edit_plan(plan, "none", np.eye(3))
    assert not new[SLICES["approach"]].any() and not new[SLICES["closing"]].any()
    assert de.unchanged_outside(plan, new)
    assert np.array_equal(new[:6], plan[:6]) and np.array_equal(new[12:], plan[12:])


def test_none_matches_the_s3_1_keep_switch():
    from affordance_vla.plan.rc365_plan import keep_mask
    plan = a_plan()
    keep = ["reach_far", "reach_near", "motion", "turn", "kind"]
    assert np.array_equal(de.edit_plan(plan, "none", np.eye(3)), plan * keep_mask(keep))


@pytest.mark.parametrize("edit", de.EDITS)
def test_no_plan_stays_no_plan_and_the_input_is_not_mutated(edit):
    assert not de.edit_plan(no_plan(), edit, quat_to_mat([0, 0, 0, 1])).any()
    plan = a_plan()
    copy = plan.copy()
    de.edit_plan(plan, edit, np.eye(3))
    assert np.array_equal(plan, copy)


def test_unknown_edit_is_an_error():
    with pytest.raises(ValueError):
        de.edit_plan(a_plan(), "sideways", np.eye(3))
