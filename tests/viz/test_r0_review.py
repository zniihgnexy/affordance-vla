"""R0 review (AFFO-65): the small pure parts of the review's data and replay code."""

import numpy as np
import pytest

from affordance_vla.viz.r0_data import Episode, hit_class, line_angle_deg, vector_angle_deg
from affordance_vla.viz.r0_overlay import overlay_frame
from affordance_vla.viz.r0_replay import KEY_NAMES, key_steps, query_before, video_stride


def test_line_angle_ignores_the_sign_but_vector_angle_does_not():
    a, b = np.array([1.0, 0, 0]), np.array([-1.0, 0, 0])
    assert line_angle_deg(a, b) == pytest.approx(0.0)
    assert vector_angle_deg(a, b) == pytest.approx(180.0)
    assert line_angle_deg(a, np.array([0, 1.0, 0])) == pytest.approx(90.0)


@pytest.mark.parametrize(
    "cm, expected",
    [
        (0.0, "hit"),
        (3.0, "hit"),
        (3.01, "position off"),
        (10.0, "position off"),
        (10.1, "wrong target"),
        (None, "nothing decoded"),
    ],
)
def test_hit_class_follows_the_review_thresholds(cm, expected):
    assert hit_class(cm) == expected


def queries(contact, n=3, every=8):
    return [{"step": every * k, "contact_world": list(contact), "plan": [0] * 21} for k in range(n)]


def test_key_steps_use_the_events_and_never_run_past_the_end():
    n = 100
    eef = np.zeros((n, 3))
    eef[:, 0] = np.linspace(1.0, 0.0, n)  # walks to the contact at the origin
    keys = key_steps(eef, queries((0, 0, 0)), first_event=60, n_steps=n)
    assert list(keys) == list(KEY_NAMES)
    assert eef[keys["approach"], 0] <= 0.10 + 1e-9 and eef[keys["approach"] - 1, 0] > 0.10
    assert keys["contact"] == 60 and keys["after"] == 80 and keys["end"] == 99
    late = key_steps(eef, queries((0, 0, 0)), first_event=95, n_steps=n)
    assert late["after"] == 99


def test_key_steps_without_an_event_take_the_closest_approach():
    n = 50
    eef = np.zeros((n, 3))
    eef[:, 0] = np.abs(np.linspace(-1, 1, n)) + 0.5  # never nearer than 0.5 m
    keys = key_steps(eef, queries((0, 0, 0)), first_event=None, n_steps=n)
    assert keys["approach"] == keys["contact"] == int(np.argmin(eef[:, 0]))


def test_video_is_at_most_twenty_seconds():
    for n, fps in ((200, 10), (750, 10), (1050, 10), (30, 10)):
        stride = video_stride(n, fps)
        assert stride >= 2 and (n / stride) / fps <= 20 + 1e-9 or n / stride < 3


def test_query_before_is_the_latest_query_at_or_before_the_step():
    q = queries((0, 0, 0), n=4)
    assert query_before(q, 0)["step"] == 0 and query_before(q, 17)["step"] == 16 and query_before(q, 1000)["step"] == 24


def make_episode(tmp_path, R, t):
    z = {
        "rgb": np.zeros((2, 224, 224, 3), np.uint8),
        "depth": np.ones((2, 224, 224), np.float16),
        "K": np.tile(np.eye(3), (2, 1, 1)),
        "T": np.tile(np.eye(4), (2, 1, 1)),
        "s21_R": R,
        "s21_t": t,
        "q7_R": R,
        "q7_t": t,
        "gt_contact_world": np.zeros(3),
        "gt_plan": np.zeros(21),
        "gt_kind": np.array("grasp"),
        "lang": np.array("x"),
    }
    np.savez(tmp_path / "frames.npz", **z)
    return Episode(tmp_path, {"id": "t_1"})


def test_world_and_heads_frame_are_inverse(tmp_path):
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    ep = make_episode(tmp_path, R, np.array([1.0, -2.0, 0.5]))
    p, d = np.array([0.3, 0.2, 0.1]), np.array([0.0, 1.0, 0.0])
    assert ep.to_s21(ep.to_world(p)) == pytest.approx(p)
    assert ep.to_s21(ep.to_world(d, direction=True), direction=True) == pytest.approx(d)
    assert ep.to_world(np.zeros(3)) == pytest.approx([1.0, -2.0, 0.5])  # the heads' origin is the base body's position


def test_overlay_keeps_the_picture_size_and_adds_a_caption_strip():
    cam = {"pos": np.zeros(3), "rot": np.eye(3), "size": 64, "focal": 60.0}
    out = overlay_frame(
        np.zeros((64, 64, 3), np.uint8),
        cam,
        np.array([0.0, 0.0, -1.0]),
        np.array([0.1, 0.0, -1.0]),
        np.array([[0, 0, -1.0], [0.2, 0, -1.0]]),
        None,
        "x",
    )
    assert out.shape == (64 + 22, 64, 3) and out.dtype == np.uint8 and out.any()
