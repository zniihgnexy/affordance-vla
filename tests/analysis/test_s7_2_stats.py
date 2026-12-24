"""Numbers of S7-2 from attempt rows (AFFO-90): pure python."""

from __future__ import annotations

import numpy as np
import pytest

from affordance_vla.analysis import s7_2_stats as st


def row(ep: int, variant: str, kept: bool, closing, reason: str = "ok", err: float = 1.0) -> dict:
    return {
        "source_episode": ep,
        "variant": variant,
        "kept": kept,
        "reason": reason if not kept else "ok",
        "plan_world": {"closing": closing},
        "closing_err_deg": err,
        "approach_err_deg": err,
        "path_err_deg": float("nan"),
    }


def line(deg: float) -> list[float]:
    return [np.cos(np.radians(deg)), np.sin(np.radians(deg)), 0.0]


ROWS = [
    row(0, "yaw:0", True, line(0)), row(0, "roll:30", True, line(30)), row(0, "roll:60", False, line(60), "slipped"),
    row(1, "yaw:0", True, line(0)), row(1, "roll:30", False, line(30), "arrival"),
    row(2, "yaw:0", True, line(0)), row(2, "roll:45", True, line(45), err=3.0), row(2, "roll:60", True, line(60)),
    row(3, "yaw:0", False, line(0), "knocked"),
]  # fmt: skip


def test_per_variant_counts_and_failure_classes() -> None:
    v = st.per_variant(ROWS)
    assert v["yaw:0"] == {"tried": 4, "kept": 3, "reasons": {"ok": 3, "knocked": 1}}
    assert v["roll:60"]["reasons"] == {"slipped": 1, "ok": 1}


def test_scene_summary_counts_pairs_by_their_closing_line_difference() -> None:
    s = st.scene_summary(ROWS, min_deg=30.0, tol_deg=0.01)
    assert (s["scenes"], s["scenes_with_a_kept_direction"], s["scenes_with_two_kept_directions"]) == (4, 3, 2)
    assert s["qualifying_scenes"] == [0, 2]  # scene 0: 30 deg (the boundary counts), scene 2: 45, 60 and 15 deg
    assert s["share_with_a_qualifying_pair"] == pytest.approx(0.5)
    assert s["pairs"] == 4 and s["pairs_qualifying"] == 4 - 1
    assert s["pair_difference_median_all_pairs_deg"] == pytest.approx(37.5)  # 30, 45, 60, 15 -> median of the four
    assert s["pair_difference_median_largest_per_scene_deg"] == pytest.approx(45.0)  # 30 and 60


def test_a_pair_just_below_the_line_does_not_count() -> None:
    rows = [row(0, "a", True, line(0)), row(0, "b", True, line(29.0))]
    assert st.scene_summary(rows, 30.0, 0.01)["scenes_with_a_qualifying_pair"] == 0


def test_variant_pair_counts() -> None:
    assert st.variant_pair_counts(ROWS)["roll:30|yaw:0"] == 1


def test_plan_vs_execution_ignores_nan_and_failed_attempts() -> None:
    p = st.plan_vs_execution(ROWS)
    assert p["n"] == 6 and p["closing_err_deg"]["median"] == pytest.approx(1.0) and p["path_err_deg"]["n"] == 0


def test_verdicts_are_reached_or_not() -> None:
    s = st.scene_summary(ROWS, 30.0, 0.01)
    v = st.verdicts(s, st.plan_vs_execution(ROWS), 30.0)
    assert v["1_half_of_scenes_with_two_directions"]["reached"]
    assert v["2_median_pair_difference_at_least_min"]["reached"]
    assert v["3_execution_error_at_most_a_third_of_the_difference"]["reached"]
    bad = st.verdicts({**s, "share_with_a_qualifying_pair": 0.2}, st.plan_vs_execution(ROWS), 30.0)
    assert not bad["1_half_of_scenes_with_two_directions"]["reached"]


def test_pushed_episodes_are_left_out_of_the_sensitivity_counts() -> None:
    rows = [
        dict(row(0, "yaw:0", True, line(0)), mug_moved_before_close_m=0.0, mug_tilt_before_close_deg=0.1),
        dict(row(0, "roll:30", True, line(30)), mug_moved_before_close_m=0.02, mug_tilt_before_close_deg=0.1),
        dict(row(1, "yaw:0", True, line(0)), mug_moved_before_close_m=0.0, mug_tilt_before_close_deg=0.0),
        dict(row(1, "roll:30", True, line(30)), mug_moved_before_close_m=0.0, mug_tilt_before_close_deg=6.0),
        dict(row(2, "yaw:0", True, line(0)), mug_moved_before_close_m=0.0, mug_tilt_before_close_deg=0.0),
        dict(row(2, "roll:30", True, line(30)), mug_moved_before_close_m=0.0, mug_tilt_before_close_deg=0.0),
    ]
    assert [st.is_pushed(r) for r in rows] == [False, True, False, True, False, False]
    assert st.scene_summary(rows, 30.0, 0.01)["scenes_with_a_qualifying_pair"] == 3
    clean = st.scene_summary(st.without_pushed(rows), 30.0, 0.01)
    assert clean["scenes"] == 3 and clean["scenes_with_a_qualifying_pair"] == 1
    assert rows[1]["kept"]  # the input is not changed
