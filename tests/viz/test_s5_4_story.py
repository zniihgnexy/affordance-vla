"""AFFO-73 (S5-4): the one-episode story (review standard v1.1): numbers under the figures and the handle check's angle wrap."""

from types import SimpleNamespace

import matplotlib
import numpy as np

matplotlib.use("Agg")

from affordance_vla.viz import s5_4_story as S  # noqa: E402


def fake_episode(opening, eef, point):
    track = {"eef": np.asarray(eef, float), "opening": np.asarray(opening, float)}
    return SimpleNamespace(track=track, plan={"start": {"point_world": list(point)}}, queries=[])


def fake_story(episodes: dict):
    story = S.Story.__new__(S.Story)
    story.rows = {g: {"success": g == "K-GT"} for g in episodes}
    story.eps = episodes
    return story


def test_story_numbers_close_reopen_and_closest_approach():
    opening = [0.02, 0.04, 0.04, 0.005, 0.005, 0.04, 0.04]
    eef = [[0.30, 0, 0], [0.20, 0, 0], [0.10, 0, 0], [0.03, 0, 0], [0.05, 0, 0], [0.2, 0, 0], [0.3, 0, 0]]
    (row,) = S.story_numbers(fake_story({"K-GT": fake_episode(opening, eef, (0, 0, 0))}))
    assert row["group"] == "K-GT" and row["success"] is True
    assert row["steps"] == 6
    assert row["min_step"] == 3 and abs(row["min_cm"] - 3.0) < 1e-9
    assert row["gripper_closed"] == 3 and row["gripper_reopened"] == 5


def test_story_numbers_never_closed_gripper_gives_none():
    (row,) = S.story_numbers(fake_story({"K-Pred": fake_episode([0.02, 0.04, 0.04], [[0.1, 0, 0]] * 3, (0, 0, 0))}))
    assert row["gripper_closed"] is None and row["gripper_reopened"] is None


def test_head_skips_empty_instance():
    story = S.Story.__new__(S.Story)
    story.cell, story.index = "M_seen", 3
    story.rows = {"C0": {"seed": 7, "task": "CoffeeSetupMug", "built": {}, "layout_id": 1, "style_id": 2}}
    assert story.head() == "M_seen · index 3 · seed 7 · CoffeeSetupMug · layout 1 / style 2"
