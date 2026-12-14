"""Pure-geometry parts of the type (a) counterfactual (AFFO-63 round 2): label transform, moving object, placement."""

import numpy as np
import pytest

from affordance_vla.affordance import category_swap as sw


def pose(rot: np.ndarray, pos) -> np.ndarray:
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rot, pos
    return out


def label(centre, closing, approach) -> dict:
    return {
        "centre": np.asarray(centre, float),
        "closing": np.asarray(closing, float),
        "approach": np.asarray(approach, float),
    }


def test_label_transform_takes_the_source_label_onto_the_target_label():
    src = label([0.1, 0.2, 0.9], [0, 1, 0], [1, 0, 0])
    dst = label([0.4, -0.1, 1.0], [1, 0, 0], [0, 1, 0])
    t = sw.label_transform(src, dst)
    np.testing.assert_allclose(t[:3, :3] @ src["centre"] + t[:3, 3], dst["centre"], atol=1e-9)
    np.testing.assert_allclose(abs(t[:3, :3] @ src["closing"] @ dst["closing"]), 1.0, atol=1e-9)
    np.testing.assert_allclose(t[:3, :3] @ src["approach"], dst["approach"], atol=1e-9)


def test_label_transform_of_a_label_with_itself_is_the_identity():
    lab = label([0.1, 0.2, 0.9], [0, 1, 0], [1, 0, 0])
    np.testing.assert_allclose(sw.label_transform(lab, lab), np.eye(4), atol=1e-9)


def test_label_transform_uses_the_smaller_turn_of_the_undirected_closing_line():
    src = label([0, 0, 0], [0, 1, 0], [1, 0, 0])
    dst = label([0, 0, 0], [0, -1, 0], [1, 0, 0])  # same line, the other sign
    t = sw.label_transform(src, dst)
    np.testing.assert_allclose(t[:3, :3], np.eye(3), atol=1e-9)


def test_moving_object_starts_at_the_new_pose_and_follows_the_source_motion():
    obj = np.stack([pose(np.eye(3), [0.0, 0.0, 0.1 * k]) for k in range(6)])
    start = pose(sw.rot_z(0.5), [1.0, 2.0, 3.0])
    new = sw.moving_object(obj, 2, start)
    np.testing.assert_allclose(new[2], start, atol=1e-9)
    np.testing.assert_allclose(new[5][:3, 3] - new[2][:3, 3], [0.0, 0.0, 0.3], atol=1e-9)


def test_place_on_floor_puts_the_lowest_point_on_the_floor_and_keeps_the_centroid():
    rng = np.random.default_rng(0)
    pts = rng.uniform(-0.05, 0.05, (200, 3))
    rot, pos = sw.place_on_floor(pts, 0.7, np.array([2.0, 3.0]), 0.9)
    world = pts @ rot.T + pos
    assert world[:, 2].min() == pytest.approx(0.9)
    np.testing.assert_allclose(world[:, :2].mean(0), [2.0, 3.0], atol=1e-9)
    assert sw.yaw_of(rot) == pytest.approx(0.7)


def test_wrap_and_horizontal_angle():
    assert sw.wrap(3 * np.pi / 2) == pytest.approx(-np.pi / 2)
    assert sw.horizontal_angle(np.array([0.0, 1.0, 5.0])) == pytest.approx(np.pi / 2)


def _demo():
    """A hand that holds a mug and drifts in it while the mug is lifted (steps 0-5; close at 1, release at 4)."""
    obj = np.stack([pose(np.eye(3), [0.0, 0.0, 0.1 * max(k - 1, 0)]) for k in range(6)])
    eef = np.stack([obj[k] @ pose(sw.rot_z(0.1 * max(k - 1, 0)), [0.02, 0.0, 0.003 * max(k - 1, 0)]) for k in range(6)])
    return eef, obj


def test_retarget_swap_keeps_the_demonstrated_slip_and_returns_the_source_path_for_the_same_object():
    eef, obj = _demo()
    targets, _ = sw.retarget_swap(eef, obj, 1, obj[1], eef[1], 4, keep_slip=True)
    np.testing.assert_allclose(targets, eef, atol=1e-9)


def test_retarget_swap_rigid_ride_drops_the_slip_by_default():
    eef, obj = _demo()
    rigid, _ = sw.retarget_swap(eef, obj, 1, obj[1], eef[1], 4)
    assert np.abs(rigid[3] - eef[3]).max() > 1e-3
    np.testing.assert_allclose(rigid[1], eef[1], atol=1e-9)


def test_retarget_swap_slip_follows_the_new_object_and_the_changed_grasp():
    eef, obj = _demo()
    start = pose(sw.rot_z(0.4), [1.0, 2.0, 0.5])
    grasp = start @ pose(sw.rot_z(0.2), [0.03, 0.0, 0.0])
    targets, grasp_obj = sw.retarget_swap(eef, obj, 1, start, grasp, None, keep_slip=True)
    np.testing.assert_allclose(targets[1], grasp, atol=1e-9)
    new_obj = sw.moving_object(obj, 1, start)
    rel = np.linalg.inv(obj[1]) @ eef[1]
    for t in (2, 3, 5):
        want = new_obj[t] @ grasp_obj @ np.linalg.inv(rel) @ np.linalg.inv(obj[t]) @ eef[t]
        np.testing.assert_allclose(targets[t], want, atol=1e-9)
