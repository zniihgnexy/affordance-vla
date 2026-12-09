"""AFFO-62: the fixed rule that picks the episodes of the failure gallery."""
from __future__ import annotations

import numpy as np

from affordance_vla.analysis import s4_0_gallery as g


def rows(label: str, results: list[int]) -> list[dict]:
    return [{"condition": label, "index": i, "success": bool(r), "seed": 100 + i, "built": {"objects": {"obj": "m"}}}
            for i, r in enumerate(results)]


def test_selection_takes_first_four_flips_and_partners_and_caps_flips() -> None:
    seen = rows("S", [1] * 20)
    cell = rows("C", [1, 1, 1, 1] + [0] * 16)          # flips at indices 4..19; cap 8 -> 4..11
    chosen = g.select_episodes(seen + cell, {"P": ["S", "C"]})
    assert {i for (c, i) in chosen if c == "C"} == {0, 1, 2, 3, *range(4, 12)}
    assert chosen[("C", 5)] == "seen solved, this failed" and chosen[("C", 0)] == "first 4"
    assert {i for (c, i) in chosen if c == "S"} == {0, 1, 2, 3, *range(4, 12)}      # first four + partners
    assert chosen[("S", 7)] == "partner" and chosen[("S", 0)] == "first 4"


def test_a_flip_among_the_first_four_carries_both_reasons_and_cells_without_flips_add_none() -> None:
    chosen = g.select_episodes(rows("S", [1, 1, 1, 1, 1]) + rows("C", [0, 1, 1, 1, 1]), {"P": ["S", "C"]})
    assert chosen[("C", 0)] == "first 4 and seen solved, this failed"
    assert ("C", 4) not in chosen and ("S", 4) not in chosen


def test_key_steps_follow_distance_and_are_ordered() -> None:
    t = np.linspace(0, 1, 101)
    eef = np.c_[1 - t, np.zeros(101), np.zeros(101)]       # moves to the part at the origin, then stops there
    eef[60:] = 0
    part = np.zeros((101, 7))
    steps = g.key_steps(eef, part)
    assert steps["contact"] == 60 and steps["approach"] == int(np.flatnonzero(np.abs(eef[:, 0]) <= 0.25)[0])
    assert steps["approach"] <= steps["contact"] <= steps["after contact"] <= steps["end"] == 100


def test_key_steps_when_the_gripper_never_gets_close() -> None:
    eef = np.c_[np.ones(31), np.zeros(31), np.zeros(31)]
    steps = g.key_steps(eef, np.zeros((31, 3)))
    assert steps["approach"] == min(10, steps["contact"])


def test_episode_table_marks_drawn_rows_and_names_the_built_object() -> None:
    r = rows("S", [1, 0])
    r[1]["built"] = {"objects": {"obj": "objaverse/mug/mug_8"}, "object_scale": [0.8, 0.8, 1.3]}
    table = g.episode_table(r, {("S", 1): "first 4"})
    assert table[0]["drawn"] is False and table[1]["drawn"] and table[1]["outcome"] == "fail"
    assert "mug_8" in table[1]["what"] and "0.80" in table[1]["what"]
