"""Object-centric retargeting of grasps (AFFO-63, S4-1): pure geometry, no simulator."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from affordance_vla.affordance import category_cf as cf


def pose(rotvec, pos):
    return cf.make_pose(Rotation.from_rotvec(rotvec).as_matrix(), pos)


@pytest.fixture
def demo():
    """A source demo: the object stays 20 steps, is carried 30 steps (lifted and moved), is released and rests."""
    n, event, release = 80, 20, 50
    obj = np.stack([pose([0, 0, 0.1], [1.0, 0.5, 0.9])] * n)
    for t in range(event, release):
        obj[t] = pose([0, 0, 0.1 + 0.02 * (t - event)], [1.0, 0.5 + 0.01 * (t - event), 0.9 + 0.005 * (t - event)])
    obj[release:] = obj[release - 1]
    grasp = pose([0.0, np.pi / 2, 0.0], [0.04, -0.02, 0.05])  # gripper pose in the object frame
    eef = np.stack([obj[min(t, release - 1)] @ grasp for t in range(n)])
    for t in range(event):  # the approach: from 30 cm away along the gripper's z axis
        back = (event - t) * 0.015
        eef[t, :3, 3] -= eef[t, :3, 2] * back
    for t in range(release, n):  # the retreat: 1 cm per step away from the object
        eef[t, :3, 3] += (t - release + 1) * 0.01 * np.array([0.0, 0.0, 1.0])
    return eef, obj, event, release, grasp


def test_identity_grasp_reproduces_the_carry_segment(demo):
    eef, obj, event, release, grasp = demo
    out = cf.retarget(eef, obj, event, cf.grasp_in_object(eef, obj, event), release=release)
    assert np.allclose(out[event:release], eef[event:release], atol=1e-9)
    assert np.allclose(out[:5], eef[:5], atol=1e-9)  # the start of the approach is unchanged


def test_new_grasp_is_reached_at_the_event_and_rides_with_the_object(demo):
    eef, obj, event, release, _ = demo
    g = cf.grasp_in_object(eef, obj, event)
    new = cf.slide_along_axis(g, np.array([0.0, 1.0, 0.0]), 0.03)
    out = cf.retarget(eef, obj, event, new, release=release)
    for t in range(event, release):
        assert np.allclose(cf.inv(obj[t]) @ out[t], new, atol=1e-9)  # object frame: constant new grasp
    assert cf.pose_error(out[event], obj[event] @ new) == pytest.approx((0.0, 0.0), abs=1e-9)


def test_retreat_continues_from_the_carried_end(demo):
    eef, obj, event, release, _ = demo
    g = cf.grasp_in_object(eef, obj, event)
    out = cf.retarget(eef, obj, event, cf.slide_along_axis(g, np.array([0.0, 1.0, 0.0]), 0.03), release=release)
    step_new = np.linalg.norm(out[release + 1, :3, 3] - out[release, :3, 3])
    step_src = np.linalg.norm(eef[release + 1, :3, 3] - eef[release, :3, 3])
    assert step_new == pytest.approx(step_src, rel=1e-6)  # the retreat keeps its shape
    assert np.allclose(out[release], out[release - 1] @ np.eye(4), atol=0.05)  # and no jump at the release


def test_approach_blend_is_smooth_and_ends_on_the_new_grasp(demo):
    eef, obj, event, _, _ = demo
    g = cf.grasp_in_object(eef, obj, event)
    out = cf.retarget(eef, obj, event, cf.rotate_about_axis(g, [0, 0, 1], [0, 0, 0], np.radians(30)), ramp=10)
    jumps = [np.linalg.norm(out[t + 1, :3, 3] - out[t, :3, 3]) for t in range(event - 1)]
    assert max(jumps) < 0.05
    assert np.allclose(out[event - 11 : event - 10], eef[event - 11 : event - 10], atol=1e-9)  # before the ramp


def test_rotate_about_axis_turns_position_and_orientation_about_the_centre():
    g = pose([0, 0, 0], [0.1, 0.0, 0.0])
    out = cf.rotate_about_axis(g, [0, 0, 1], [0.0, 0.0, 0.0], np.pi / 2)
    assert np.allclose(out[:3, 3], [0.0, 0.1, 0.0], atol=1e-12)
    assert np.allclose(out[:3, :3], Rotation.from_euler("z", 90, degrees=True).as_matrix(), atol=1e-12)
    away = cf.rotate_about_axis(g, [0, 0, 1], [0.1, 0.0, 0.0], np.pi)  # about a point on the grasp: it stays
    assert np.allclose(away[:3, 3], [0.1, 0.0, 0.0], atol=1e-12)


def test_slide_keeps_orientation_and_moves_by_distance():
    g = pose([0.3, 0.2, 0.1], [0.0, 0.0, 0.0])
    out = cf.slide_along_axis(g, [0, 3.0, 0], 0.05)
    assert np.allclose(out[:3, :3], g[:3, :3]) and np.allclose(out[:3, 3], [0.0, 0.05, 0.0])


def test_pose_helpers_roundtrip_and_error_units():
    a = pose([0.1, 0.2, 0.3], [1, 2, 3])
    assert np.allclose(cf.inv(a) @ a, np.eye(4))
    b = pose([0.0, 0.0, 0.5], [1, 2, 3.2])
    pos, rot = cf.pose_error(a, a @ np.eye(4))
    assert (pos, rot) == pytest.approx((0.0, 0.0))
    assert cf.pose_error(pose([0, 0, 0], [0, 0, 0]), pose([0, 0, 0.5], [0, 0, 0.2])) == pytest.approx((0.2, 0.5))
    assert cf.blend_poses(a, b, 0.0) is not a and np.allclose(cf.blend_poses(a, b, 1.0), b)


def test_instruction_changes_only_when_the_named_side_changes():
    from affordance_vla.sim.rc365_cf_sample import NewGrasp, instruction

    same = NewGrasp(np.eye(4), "right", "right", {})
    assert instruction("CoffeeSetupMug", "Pick up the mug.", same) == ("Pick up the mug.", False)
    moved = NewGrasp(np.eye(4), "left", "right", {})
    text, changed = instruction("CoffeeSetupMug", "Pick up the mug.", moved)
    assert changed and "left" in text and text.startswith("Pick up the mug.")
    end = NewGrasp(np.eye(4), "middle", "far", {})
    text, changed = instruction("OpenDrawer", "Open the drawer.", end)
    assert changed and "middle" in text
