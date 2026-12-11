"""AFFO-66 (S5-1): key frames of an episode."""
import numpy as np

from affordance_vla.analysis.s5_1_keyframes import APPROACH_LEAD, POST_STEPS, distance_curves, frame_index, key_steps


def test_key_steps_from_the_first_event():
    k = key_steps(300, 120, None, None)
    assert k == {"approach": 120 - APPROACH_LEAD, "contact": 120, "post": 120 + POST_STEPS, "end": 300, "contact_kind": "event"}
    assert key_steps(100, 90, None, None)["post"] == 100 and key_steps(100, 10, None, None)["approach"] == 0


def test_key_steps_without_an_event_use_the_closest_approach():
    eef = np.array([[0, 0, 1.0], [0, 0, 0.5], [0, 0, 0.1], [0, 0, 0.4]])
    k = key_steps(3, None, eef, [0, 0, 0])
    assert k["contact"] == 2 and k["contact_kind"] == "closest approach"
    assert key_steps(10, None, None, None)["contact_kind"] == "no data"


def test_frame_index_and_distances():
    assert frame_index(7) == 3
    d = distance_curves(np.array([[0, 0, 0.0], [0, 0, 1.0]]), np.array([0, 0, 1.0]), [0, 0, 0.0])
    np.testing.assert_allclose(d["to_true"], [0, 1]) and np.testing.assert_allclose(d["to_plan"], [1, 0])
    assert distance_curves(np.zeros((2, 3)), None, [0, 0, 0])["to_plan"] is None
