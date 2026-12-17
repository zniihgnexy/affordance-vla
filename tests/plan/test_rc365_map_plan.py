"""AFFO-60 (S3-2): the frames of a map's record and of AFFO-20's plan, and the record -> plan step."""

import numpy as np
import pytest

from affordance_vla.affordance.record import Grasp, Part, Record
from affordance_vla.plan.rc365_map_plan import (
    WORLD,
    Framed,
    map_plan_from_record,
    plan_from_map,
    q7_pose,
    s2_1_pose,
)
from affordance_vla.plan.rc365_plan import PlanEvent, canonical_line, plan_vector
from affordance_vla.viz.framed import Q7_FRAME, S2_1_FRAME


def rot_z(a: float) -> np.ndarray:
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def quat_z(a: float) -> list[float]:  # (x, y, z, w)
    return [0.0, 0.0, np.sin(a / 2), np.cos(a / 2)]


S_POSE = s2_1_pose(rot_z(0.4), np.array([1.0, 2.0, 0.7]))  # the base body at the label frame
OBS = {"state.base_position": [1.3, 2.2, 0.0], "state.base_rotation": quat_z(0.9)}  # the robot has moved since


def record_in_s(point, approach, closing, tag=S2_1_FRAME) -> Record:
    g = Grasp("g0", "x", list(point), list(approach), list(closing), 0.0, 0.0)
    return Record(
        Part("p", "x", "base", "estimate", 1.0, ""), [g], None, selected="g0", meta={"frame_tag": tag}, frame="base"
    )


def test_a_pose_round_trips_and_refuses_another_frame():
    pt = Framed(S2_1_FRAME, np.array([0.3, -0.2, 0.5]))
    back = S_POSE.from_world(S_POSE.to_world(pt))
    assert np.allclose(back.xyz, pt.xyz) and back.frame == S2_1_FRAME
    with pytest.raises(ValueError):
        q7_pose(OBS).to_world(pt)  # a base-frame pose given a point of the heads' frame
    with pytest.raises(ValueError):
        S_POSE.from_world(pt)  # not in the world


def test_the_record_goes_through_the_world_into_the_current_base_frame():
    world_contact = np.array([2.0, 3.0, 1.1])
    approach_w, closing_w = np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])
    s = lambda v, d: S_POSE.from_world(Framed(WORLD, v, d)).xyz  # noqa: E731
    mp = map_plan_from_record(record_in_s(s(world_contact, False), s(approach_w, True), s(closing_w, True)), S_POSE)
    assert np.allclose(mp.contact, world_contact) and np.allclose(mp.approach, approach_w)
    truth = PlanEvent("slide", np.zeros(3), np.zeros(3), np.zeros(3), np.array([1.0, 0, 0]), np.zeros(3))
    gripper = np.array([0.4, 0.0, 0.9])
    plan = plan_from_map(mp, OBS, truth, gripper)
    pose = q7_pose(OBS)
    expected = plan_vector(
        PlanEvent(
            "slide",
            pose.R.T @ (world_contact - pose.t),
            pose.R.T @ approach_w,
            canonical_line(pose.R.T @ closing_w),
            truth.motion,
            truth.turn,
        ),
        gripper,
    )
    assert np.allclose(plan, expected, atol=1e-6)


def test_a_record_of_another_frame_is_refused_and_no_map_is_no_plan():
    with pytest.raises(ValueError):
        map_plan_from_record(record_in_s([0, 0, 0], [0, 0, 1], [1, 0, 0], tag=Q7_FRAME), S_POSE)
    truth = PlanEvent("grasp", np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3))
    assert not plan_from_map(None, OBS, truth, np.zeros(3)).any()
