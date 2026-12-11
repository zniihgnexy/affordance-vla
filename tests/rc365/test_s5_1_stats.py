"""AFFO-66 (S5-1): the pre-registered statistics, on rows built by hand."""
import math

import pytest

from affordance_vla.analysis import s5_1_stats as st


def row(group, cell, index, success, **plan):
    return {"group": group, "condition": cell, "index": index, "success": success, "plan": plan or None}


def rows_for(table):
    """table[(group, cell)] = list of 0/1 over indices."""
    return [row(g, c, i, bool(v)) for (g, c), vs in table.items() for i, v in enumerate(vs)]


def test_paired_difference_counts_and_point():
    rows = rows_for({("K-GT", "M_tall_thin"): [1, 1, 0, 1], ("C0", "M_tall_thin"): [0, 1, 0, 0]})
    d = st.paired_difference(rows, "K-GT", "C0", "M_tall_thin")
    assert d["pairs"] == 4 and d["difference"] == pytest.approx(0.5)
    assert (d["a_only"], d["b_only"], d["both"], d["neither"]) == (2, 0, 1, 1)
    assert d["ci95"][0] <= 0.5 <= d["ci95"][1]


def test_bootstrap_is_fixed_and_a_constant_difference_has_a_point_interval():
    rows = rows_for({("K-GT", "M_tall_thin"): [1] * 20, ("C0", "M_tall_thin"): [0] * 20})
    d = st.paired_difference(rows, "K-GT", "C0", "M_tall_thin")
    assert d["ci95"] == [1.0, 1.0]
    assert st.resamples(range(5), 3) == st.resamples(range(5), 3)


def test_retained_gain_and_undefined_denominator():
    rows = rows_for({("K-Pred", "M_tall_thin"): [1, 1, 0, 0] * 5, ("K-GT", "M_tall_thin"): [1, 1, 1, 0] * 5,
                     ("C0", "M_tall_thin"): [0, 0, 0, 0] * 5})
    r = st.retained_gain(rows, "K-Pred", "K-GT", "C0", "M_tall_thin")
    assert r["retained"] == pytest.approx(0.4 / 0.6) and r["defined"]
    flat = rows_for({("K-Pred", "M_tall_thin"): [1, 0], ("K-GT", "M_tall_thin"): [0, 0], ("C0", "M_tall_thin"): [0, 1]})
    r = st.retained_gain(flat, "K-Pred", "K-GT", "C0", "M_tall_thin")
    assert r["retained"] is None and not r["defined"]


def test_pass_lines():
    n = 40
    rows = rows_for({
        ("C0", "M_tall_thin"): [0] * 30 + [1] * 10, ("I-GT", "M_tall_thin"): [0] * 30 + [1] * 10,
        ("K-GT", "M_tall_thin"): [1] * 30 + [1] * 10, ("K-Pred", "M_tall_thin"): [1] * 20 + [0] * 10 + [1] * 10,
        ("C0", "M_seen"): [1] * 30 + [0] * 10, ("K-GT", "M_seen"): [1] * n})
    p = st.pass_lines(rows)
    assert p["line1_k_gt_minus_c0"]["passes"] and p["line2_k_gt_minus_i_gt"]["passes"]
    assert p["line3_retained_main"]["retained"] == pytest.approx(20 / 30) and p["line3_retained_main"]["passes"]
    assert p["line1_gap_difference"]["gap_difference"] < 0


def plan(point, centre=None, **more):
    return {"start": {"point_world": point, "centre_world": centre or point}, **more}


def test_classes_for_each_group():
    near, far = [0.0, 0.0, 0.0], [0.0, 0.0, 0.07]
    ok = row("K-GT", "M_seen", 0, True, **plan(near), first_event_to_point_m=0.02)
    assert st.classify(ok) == ("success", None)
    failed = row("K-GT", "M_seen", 1, False, **plan(near), first_event_to_point_m=0.02)
    assert st.classify(failed) == ("followed_failed", None)
    away = row("K-GT", "M_seen", 2, False, **plan(near), first_event_to_point_m=0.2)
    assert st.classify(away) == ("not_followed", None)
    never = row("K-GT", "M_seen", 3, False, **plan(near), first_event_to_point_m=None)
    assert st.classify(never)[0] == "not_followed"
    c0 = row("C0", "M_seen", 4, False, **plan(near), first_event_to_point_m=0.08)
    assert st.classify(c0) == ("not_followed", None)
    off = row("K-Pred", "M_seen", 5, False, **plan(near, pred_contact_world=far), first_event_to_point_m=0.01)
    assert st.classify(off) == ("record_wrong", "position off") and st.pick_class(off) == "position off"
    wrong = row("K-Pred", "M_seen", 6, False, **plan(near, pred_contact_world=[0.0, 0.0, 0.2]), first_event_to_point_m=0.01)
    assert st.classify(wrong) == ("record_wrong", "wrong target")
    hit = row("K-Pred", "M_seen", 7, True, **plan(near, pred_contact_world=[0.0, 0.0, 0.02]), first_event_to_point_m=0.02)
    assert st.classify(hit) == ("success", None) and st.pick_class(hit) == "hit"
    nothing = row("K-Pred", "M_seen", 8, False, **plan(near, pred_contact_world=None), first_event_to_point_m=0.02)
    assert st.classify(nothing) == ("record_wrong", "nothing decoded")
    assert st.classify(row("K-GT", "M_seen", 9, False))[0] == "other"
    assert math.isclose(st.record_contact_m(off), 0.07)


def test_selection_first_two_then_disagreement_k_gt_win_first():
    c0 = [1, 1, 0, 0, 0, 0, 0, 0]
    kg = [1, 1, 0, 1, 0, 0, 1, 1]
    ig = [0, 1, 1, 0, 0, 0, 0, 0]
    rows = rows_for({("C0", "M_tall_thin"): c0, ("K-GT", "M_tall_thin"): kg, ("I-GT", "M_tall_thin"): ig})
    chosen = st.select_episodes(rows, "M_tall_thin")
    assert chosen["indices"] == [0, 1, 3, 6]
    assert chosen["reason"]["3"] == "k_gt_success_c0_fail" and chosen["has_success"] and chosen["has_failure"]
    assert st.select_episodes([], "M_tall_thin")["indices"] == []


def test_errors_summary_reads_first_event_pose():
    r = row("K-GT", "M_seen", 0, True, **plan([0, 0, 0]), first_event_to_point_m=0.04,
            first_event_pose={"approach_err_deg": 10.0, "closing_err_deg": 30.0})
    e = st.errors([r], "K-GT", "M_seen")
    assert e["first_event_cm"]["median"] == pytest.approx(4.0) and e["approach_deg"]["within_20"] == 1.0
    assert e["closing_deg"]["within_20"] == 0.0 and e["first_event_within_5cm"] == {"count": 1, "of": 1}
