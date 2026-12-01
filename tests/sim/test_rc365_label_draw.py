import numpy as np
import pytest

from affordance_vla.sim import rc365_label_draw as draw

EYE = list(np.eye(3).ravel())


def _part_event(joint_type, axis, anchor, contact, q_later, part="stove_knob_front_left"):
    return {
        "kind": "part", "part": part, "step": 7, "touch_steps": 5, "points": [list(contact)], "fingers": [True, True],
        "part_pos": [0.0, 0.0, 0.0], "part_rot": EYE, "ee_pos": [0, 0, 0], "ee_rot": EYE, "grasp_centre": list(contact),
        "base_pos": [0, 0, 0], "base_rot": EYE, "ee_later": [0.0, 0.0, 0.0], "motion_steps": 20, "joint": "j",
        "joint_type": joint_type, "joint_axis": list(axis), "joint_anchor": list(anchor), "q_start": 0.0,
        "q_later": q_later, "q_end": q_later,
    }


def _result(event):
    return {"task": "T", "split": "pretrain", "episode": 0, "events": [event]}


def test_a_knob_is_drawn_as_a_turn_axis_with_a_sign_not_a_translation():
    knob = _part_event(3, [0, 0, 1], [0, 0, 0], [0.005, 0, 0], q_later=-1.5)
    drawing = draw.drawing_from_result(_result(knob))
    assert drawing.kind == "part" and drawing.step == 7 and drawing.joint == "j"
    assert "turns about" in drawing.notes["motion"] and "sign -1" in drawing.notes["motion"]
    colours = [line.rgba for line in drawing.lines]
    assert draw.PURPLE in colours and draw.GREEN not in colours


def test_a_slide_joint_gives_a_green_arrow_along_the_axis_with_the_joint_sign():
    drawer = _part_event(2, [0, 1, 0], [0, 0, 0], [0.0, 0.1, 0.0], q_later=0.2, part="drawer_handle")
    drawing = draw.drawing_from_result(_result(drawer))
    arrow = next(line for line in drawing.lines if line.rgba == draw.GREEN)
    assert np.allclose(np.asarray(arrow.end) - np.asarray(arrow.start), [0, draw.ARROW_M, 0])
    assert "slides along" in drawing.notes["motion"]


def test_a_part_that_did_not_move_says_so_and_draws_no_motion():
    still = _part_event(2, [0, 1, 0], [0, 0, 0], [0.0, 0.1, 0.0], q_later=0.0, part="drawer_handle")
    drawing = draw.drawing_from_result(_result(still))
    assert "does not move" in drawing.notes["motion"]
    assert draw.GREEN not in [line.rgba for line in drawing.lines]


def test_an_object_grasp_marks_the_grasp_centre_and_the_closing_line():
    grasp = {"kind": "object", "object": "obj", "step": 12, "hold_steps": 30, "lift_m": 0.1,
             "grasp_centre": [1.0, 2.0, 0.9], "ee_rot": EYE}
    drawing = draw.drawing_from_result({"events": [grasp], "objects": {"obj": {"category": "mug"}}})
    assert drawing.kind == "object" and np.allclose(drawing.contact, [1.0, 2.0, 0.9])
    closing = drawing.lines[0]
    assert np.allclose((np.asarray(closing.start) + np.asarray(closing.end)) / 2, [1.0, 2.0, 0.9])
    assert "mug" in drawing.notes["contact"] and "rises 10 cm" in drawing.notes["motion"]


def test_an_episode_without_events_has_nothing_to_draw():
    assert draw.drawing_from_result({"events": []}) is None


def test_the_sign_window_changes_which_motion_is_drawn():
    knob = _part_event(3, [0, 0, 1], [0, 0, 0], [0.005, 0, 0], q_later=-1.5)
    knob["q_end"] = 2.0
    one_second = draw.drawing_from_result(_result(knob), window="1s")
    whole = draw.drawing_from_result(_result(knob), window="end")
    assert "sign -1" in one_second.notes["motion"] and "sign +1" in whole.notes["motion"]


@pytest.mark.parametrize("task_name", ["a", "b"])
def test_drawings_are_immutable(task_name):
    drawing = draw.drawing_from_result(_result(_part_event(2, [0, 1, 0], [0, 0, 0], [0, 0.1, 0], 0.2)))
    with pytest.raises(Exception):
        drawing.step = 3
