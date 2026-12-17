"""S3-1 single-field edits: the plan change, the expected chunk change, and when an edit is not defined."""
import numpy as np
import pytest

from affordance_vla.analysis.field_edits import FIELDS, angle_between, field_edits, rotation, window
from affordance_vla.plan.rc365_plan import SLICES

CFG = {"angle_deg": {"approach": 45.0, "closing": 45.0, "motion": 45.0}, "min_demo_alignment": 0.5, "controls": 2,
       "approach_steps": 10, "min_window_steps": 5, "min_pre_steps": 6, "min_post_steps": 6, "max_vertical": 0.9,
       "min_sin": 0.3, "rot_scale_rad": 0.09}
H = 16


def make_plan():
    plan = np.zeros(21, np.float32)
    plan[6:9] = [1.0, 0.0, 0.0]  # approach: +x
    plan[9:12] = [0.0, 1.0, 0.0]  # closing line: y
    plan[12:15] = [0.0, -1.0, 0.0]  # motion: -y
    plan[18:21] = [0, 1, 0]
    return plan


def make_chunk():
    chunk = np.zeros((H, 12), np.float32)
    chunk[:, 0] = 0.5
    chunk[:, 1] = -0.5
    return chunk


def rng():
    return np.random.default_rng(0)


def test_rotation_turns_a_vector_by_the_angle_about_the_axis():
    turned = rotation(np.array([0.0, 0, 1]), np.pi / 2) @ np.array([1.0, 0, 0])
    assert np.allclose(turned, [0, 1, 0], atol=1e-12)
    assert np.isclose(angle_between([1, 0, 0], turned), np.pi / 2)


def test_window_counts_entries_before_and_after_the_event():
    assert window("approach", 90, 100, H, 10).sum() == 10 and window("closing", 90, 100, H, 10).sum() == 10
    assert window("motion", 90, 100, H, 10).sum() == 6 and window("approach", 60, 100, H, 10).sum() == 0


@pytest.mark.parametrize("field", ["approach", "motion"])
def test_translation_fields_change_one_slice_and_turn_the_window_actions(field):
    plan, chunk = make_plan(), make_chunk()
    step = 86 if field == "approach" else 92
    real, *controls = field_edits(plan, chunk, step, 100, field, rng(), CFG)
    assert real.valid and len(controls) == 2
    changed = np.flatnonzero(real.plan != plan)
    assert set(changed) <= set(range(SLICES[field].start, SLICES[field].stop))
    assert np.isclose(angle_between(real.plan[SLICES[field]], plan[SLICES[field]]), np.deg2rad(45.0), atol=1e-5)
    rows = window(field, step, 100, H, 10)
    assert real.mask[rows, :3].all() and real.mask.sum() == 3 * rows.sum()
    after = chunk[rows, :3] + real.label_change[rows, :3]  # turned actions keep their length
    assert np.allclose(np.linalg.norm(after, axis=1), np.linalg.norm(chunk[rows, :3], axis=1), atol=1e-5)
    for control in controls:  # same size, another direction
        assert np.isclose(angle_between(control.plan[SLICES[field]], plan[SLICES[field]]), np.deg2rad(45.0), atol=1e-5)
        assert not np.allclose(control.plan, real.plan)


def test_closing_turns_the_wrist_about_the_approach_direction_in_total_by_the_angle():
    plan, chunk = make_plan(), make_chunk()
    plan[9:12] = [0.0, 0.0, 1.0]
    real, control, _ = field_edits(plan, chunk, 92, 100, "closing", rng(), CFG)
    assert real.valid and real.mask[:8, 3:6].all() and not real.mask[8:].any()
    total = real.label_change[:8, 3:6].sum(axis=0) * CFG["rot_scale_rad"]
    assert np.isclose(np.linalg.norm(total), np.deg2rad(45.0), atol=1e-5)
    assert abs(total @ np.array([1.0, 0, 0])) > 0.99 * np.deg2rad(45.0)  # about the approach direction
    assert abs(np.dot(total / np.linalg.norm(total), [0, 0, 1])) < 1e-6 and control.valid
    assert np.isclose(abs(real.plan[9:12] @ plan[9:12]), np.cos(np.deg2rad(45.0)), atol=1e-5)


def test_edits_that_cannot_be_defined_are_marked_invalid():
    plan, chunk = make_plan(), make_chunk()
    assert not any(e.valid for e in field_edits(plan, chunk, 70, 100, "approach", rng(), CFG))  # window outside
    assert not any(e.valid for e in field_edits(plan, chunk, 98, 100, "closing", rng(), CFG))  # 2 steps to the event
    assert all(e.valid for e in field_edits(plan, chunk, 98, 100, "motion", rng(), CFG))  # 14 entries after the event
    grasp = make_plan()
    grasp[12:15] = 0.0
    assert not any(e.valid for e in field_edits(grasp, chunk, 92, 100, "motion", rng(), CFG))  # a grasp has no motion
    vertical = make_plan()
    vertical[6:9] = [0, 0, 1]
    assert not any(e.valid for e in field_edits(vertical, chunk, 86, 100, "approach", rng(), CFG))
    along = make_plan()
    along[9:12] = [1, 0, 0]  # closing line along the approach direction: turning about it changes nothing
    assert not any(e.valid for e in field_edits(along, chunk, 92, 100, "closing", rng(), CFG))
    with pytest.raises(ValueError):
        field_edits(plan, chunk, 92, 100, "reach", rng(), CFG)


def test_edits_are_reproducible_from_the_generator_and_leave_the_input_untouched():
    plan, chunk = make_plan(), make_chunk()
    before = plan.copy()
    a = field_edits(plan, chunk, 86, 100, "approach", np.random.default_rng(3), CFG)
    b = field_edits(plan, chunk, 86, 100, "approach", np.random.default_rng(3), CFG)
    assert all(np.array_equal(x.plan, y.plan) for x, y in zip(a, b)) and np.array_equal(plan, before)
    assert set(FIELDS) == {"approach", "closing", "motion"}


def test_approach_and_motion_edits_need_a_demonstration_that_moves_along_the_field():
    plan, chunk = make_plan(), make_chunk()
    chunk[:, 0], chunk[:, 1] = 0.0, 0.5  # the demonstration moves along +y, not along the approach (+x) or motion (-y)
    assert not any(e.valid for e in field_edits(plan, chunk, 86, 100, "approach", rng(), CFG))
    assert not any(e.valid for e in field_edits(plan, chunk, 92, 100, "motion", rng(), CFG))
    assert all(e.valid for e in field_edits(plan, chunk, 92, 100, "closing", rng(), CFG))  # closing does not use it
