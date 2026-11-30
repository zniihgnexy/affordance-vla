"""The headless closed-loop runner and the sweep tables, on fake controllers (no simulator needed)."""
import numpy as np
import pytest

from affordance_vla.sim.closed_loop import Episode, run_closed_loop, tile_frames, write_video
from affordance_vla.sim.closed_loop_libero import shift_vector
from affordance_vla.sim.closed_loop_sweep import row_of, shift_direction, success_table


class CountingController:
    """Moves a point towards 3 in 1-unit steps; phase 'go' until it is there, then 'done'."""

    phase = "go"

    def __init__(self) -> None:
        self.position = 0.0

    @property
    def finished(self) -> bool:
        return self.position >= 3

    def act(self, obs: dict) -> np.ndarray:
        self.phase = "go" if obs["x"] < 2 else "arrive"
        return np.array([1.0])


class FakeCamera:
    def __init__(self, state: dict) -> None:
        self.state = state

    def frame(self) -> np.ndarray:
        return np.full((8, 8, 3), int(self.state["x"]) * 10, dtype=np.uint8)


def make_loop(max_steps: int = 50, settle_steps: int = 0, with_camera: bool = True) -> Episode:
    controller, state = CountingController(), {"x": 0.0}

    def step(action: np.ndarray) -> dict:
        state["x"] += float(action[0])
        controller.position = state["x"]
        return dict(state)

    return run_closed_loop(controller, dict(state), step, lambda: state["x"] >= 3,
                           FakeCamera(state) if with_camera else None, max_steps, frame_every=1,
                           settle_action=np.array([0.0]), settle_steps=settle_steps)


def test_runner_stops_when_the_controller_is_finished_and_records_phases():
    episode = make_loop()
    assert (episode.success, episode.steps) == (True, 3)
    assert [name for name, _ in episode.phases] == ["go", "arrive"]
    assert episode.frames.shape == (4, 8, 8, 3)  # the first frame and one per step


def test_runner_stops_at_the_step_limit_and_reports_the_goal_check():
    episode = make_loop(max_steps=2)
    assert (episode.success, episode.steps) == (False, 2)


def test_settling_steps_add_frames_but_not_steps():
    episode = make_loop(settle_steps=5)
    assert episode.steps == 3 and len(episode.frames) == 4 + 5


def test_runner_without_camera_has_no_frames():
    assert make_loop(with_camera=False).frames is None


def test_video_is_written_and_tiled_clips_hold_their_last_frame(tmp_path):
    short, long = np.zeros((2, 16, 16, 3), np.uint8), np.ones((5, 16, 16, 3), np.uint8)
    tiled = tile_frames([short, long], ["a", "b"])
    assert tiled.shape == (5, 16, 32, 3)
    assert write_video(tiled, tmp_path / "x" / "clip.mp4", fps=5).stat().st_size > 0


def test_success_table_counts_and_bounds():
    rows = [{"shift_m": 0.0, "success": True}] * 4 + [{"shift_m": 0.04, "success": False}] * 3 \
        + [{"shift_m": 0.04, "success": True}]
    table = success_table(rows, ["shift_m"])
    assert [(line["shift_m"], line["wins"], line["n"]) for line in table] == [(0.0, 4, 4), (0.04, 1, 4)]
    assert table[1]["rate"] == 0.25 and 0 <= table[1]["low"] < 0.25 < table[1]["high"] <= 1


def test_success_table_can_group_by_any_boolean_column():
    rows = [{"k": 1, "held": True, "success": False}, {"k": 1, "held": False, "success": False}]
    assert success_table(rows, ["k"], outcome="held")[0]["wins"] == 1


def test_shift_directions_cycle_through_four_and_vanish_without_shift():
    assert [shift_direction(0.02, e) for e in range(5)] == [0.0, 90.0, 180.0, 270.0, 0.0]
    assert shift_direction(0.0, 3) == 0.0


@pytest.mark.parametrize("deg, expected", [(0, (0.04, 0)), (90, (0, 0.04)), (180, (-0.04, 0)), (270, (0, -0.04))])
def test_shift_vector_lies_in_the_table_plane(deg, expected):
    vector = shift_vector(0.04, deg)
    assert vector[:2] == pytest.approx(expected, abs=1e-12) and vector[2] == 0.0


def test_row_of_keeps_extras_outcome_and_phases():
    episode = Episode(True, 12, (("above", 0), ("close", 7)), None, {"task": 2})
    row = row_of(episode)
    assert row["task"] == 2 and row["success"] and row["steps"] == 12 and row["phases"] == [["above", 0], ["close", 7]]
    assert row["video"] is None


def test_direction_table_names_the_axes():
    from report.closed_loop_helpers import direction_table

    rows = [{"shift_m": 0.02, "shift_deg": 0.0, "success": True, "held": True},
            {"shift_m": 0.02, "shift_deg": 90.0, "success": False, "held": True},
            {"shift_m": 0.04, "shift_deg": 90.0, "success": False, "held": False}]
    assert direction_table(rows, 0.02) == [{"direction": "+x", "success": "1/1", "held": "1/1"},
                                           {"direction": "+y", "success": "0/1", "held": "1/1"}]
