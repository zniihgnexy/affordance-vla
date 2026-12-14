"""S3-1 pose at the first event: the closing-line convention, the angle errors, an unmoved gripper."""
import numpy as np
import pytest

from affordance_vla.plan.rc365_plan import PlanEvent, approach_direction, canonical_line, plan_vector
from affordance_vla.plan.rc365_pose import CLOSING_AXIS, closing_line, direction_angle_deg, event_pose, line_angle_deg


def quat_about_z(angle):
    return np.array([0.0, 0.0, np.sin(angle / 2), np.cos(angle / 2)])


def test_closing_line_is_the_y_axis_of_the_relative_rotation_and_has_no_sign():
    assert CLOSING_AXIS == 1
    assert np.allclose(closing_line(np.array([0.0, 0, 0, 1])), [0, 1, 0])
    assert np.allclose(closing_line(quat_about_z(np.pi / 2)), canonical_line([-1.0, 0, 0]))  # y turned onto -x


def test_angles():
    assert line_angle_deg([0, 1, 0], [0, -1, 0]) == pytest.approx(0.0, abs=1e-5)
    assert line_angle_deg([1, 0, 0], [0, 1, 0]) == pytest.approx(90.0)
    assert direction_angle_deg([1, 0, 0], [-1, 0, 0]) == pytest.approx(180.0)


def test_event_pose_reads_the_motion_over_the_last_steps_and_the_closing_line():
    path = np.stack([np.linspace(0, 0.1, 11), np.zeros(11), np.zeros(11)], axis=1)  # 1 cm per step along +x
    pose = event_pose(path, quat_about_z(np.deg2rad(30)), np.array([1.0, 0, 0]), np.array([0.0, 1, 0]))
    assert pose["approach_err_deg"] == pytest.approx(0.0, abs=1e-4)
    assert pose["closing_err_deg"] == pytest.approx(30.0, abs=1e-3)
    assert np.allclose(pose["approach_motion"], approach_direction(path, 10), atol=1e-4)


def test_an_unmoved_gripper_has_no_approach_error():
    pose = event_pose(np.zeros((11, 3)), np.array([0.0, 0, 0, 1]), np.array([1.0, 0, 0]), np.array([0.0, 1, 0]))
    assert pose["approach_err_deg"] is None and pose["closing_err_deg"] == pytest.approx(0.0, abs=1e-5)


def test_the_plan_vector_still_carries_the_directions_the_pose_is_compared_with():
    event = PlanEvent("grasp", np.zeros(3), np.array([1.0, 0, 0]), np.array([0.0, 1, 0]), np.zeros(3), np.zeros(3))
    plan = plan_vector(event, np.zeros(3))
    assert np.allclose(plan[6:9], [1, 0, 0]) and np.allclose(plan[9:12], [0, 1, 0])
