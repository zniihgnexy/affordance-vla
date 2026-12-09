"""AFFO-62: geometry of the failure-gallery overlays (projection, action-chunk path, frame / query lookup)."""
import numpy as np

from affordance_vla.analysis.s4_0_draw import CHUNK_METRES, base_yaw, chunk_at, chunk_path, frame_index, project


def test_project_divides_by_depth():
    matrix = np.array([[100.0, 0, 128, 0], [0, 100.0, 128, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    pixels = project(matrix, np.array([[0.1, -0.2, 2.0], [0.0, 0.0, 1.0]]))
    assert np.allclose(pixels, [[(10 + 256) / 2, (-20 + 256) / 2], [128, 128]])


def test_base_yaw_of_quarter_turn_about_z():
    s = np.sqrt(0.5)
    assert np.isclose(base_yaw(np.array([0, 0, s, s])), np.pi / 2)
    assert np.isclose(base_yaw(np.array([0, 0, 0, 1.0])), 0.0)


def test_chunk_path_starts_at_the_gripper_and_turns_with_the_base():
    actions = np.zeros((16, 12))
    actions[:, 0] = 1.0  # forward in the base frame
    start = np.array([1.0, 2.0, 0.5])
    straight = chunk_path(start, 0.0, actions)
    turned = chunk_path(start, np.pi / 2, actions)
    assert straight.shape == (17, 3) and np.allclose(straight[0], start)
    assert np.allclose(straight[-1], start + [16 * CHUNK_METRES, 0, 0])
    assert np.allclose(turned[-1], start + [0, 16 * CHUNK_METRES, 0], atol=1e-9)


def test_frame_index_and_chunk_at():
    assert frame_index(np.array([0, 2, 4, 6]), 5) in (2, 3)
    assert frame_index(np.array([0, 2, 4, 6]), 100) == 3
    steps = np.array([0, 8, 16])
    assert chunk_at(steps, 0) == 0 and chunk_at(steps, 15) == 1 and chunk_at(steps, 99) == 2
    assert chunk_at(np.array([5, 13]), 2) is None
