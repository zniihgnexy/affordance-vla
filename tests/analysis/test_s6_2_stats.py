"""AFFO-83 (S6-2): the pre-registered verdict rule and the plan-vector audit, on made-up episodes."""
import math

import pytest

from affordance_vla.analysis import s6_2_stats as s6

N = 40


def row(group, cell, i, success, closing=None, approach=None, seed=None):
    pose = None if closing is None else {"closing_err_deg": closing, "approach_err_deg": approach}
    return {"group": group, "condition": cell, "index": i, "success": success, "seed": seed or 1000 + i,
            "built": {"variant": cell}, "plan": {"first_event_pose": pose, "start": {"centre_world": [0, 0, 0], "point_world": [0, 0, 0]},
                                                 "first_event_to_point_m": 0.02}}


def rows_for(cell, ref=(20.0, 50.0, 0.4), new=(20.0, 50.0, 0.4), group="K-GT-Dwrong"):
    out = []
    for i in range(N):
        out.append(row("K-GT", cell, i, int(i < ref[2] * N), ref[0] + (i % 3), ref[1] + (i % 5)))
        out.append(row(group, cell, i, int(i < new[2] * N), new[0] + (i % 3), new[1] + (i % 5)))
    return out


def test_identical_groups_are_not_used():
    c = s6.compare(rows_for("M_seen"), "K-GT-Dwrong", "M_seen")
    assert c["verdict"]["verdict"] == "not used"
    assert c["closing_deg"]["median_deg"] == 0 and c["success"]["difference"] == 0


def test_a_big_closing_line_change_is_used():
    c = s6.compare(rows_for("M_seen", new=(45.0, 50.0, 0.4)), "K-GT-Dwrong", "M_seen")
    assert c["closing_deg"]["median_deg"] == pytest.approx(25.0)
    assert c["verdict"]["verdict"] == "used" and c["verdict"]["closing_clause"]


def test_a_big_drop_in_success_alone_is_used():
    c = s6.compare(rows_for("M_seen", new=(20.0, 50.0, 0.1)), "K-GT-Dwrong", "M_seen")
    assert c["verdict"]["success_clause"] and c["verdict"]["verdict"] == "used"


def test_a_change_in_between_is_weak():
    c = s6.compare(rows_for("M_seen", new=(30.0, 50.0, 0.4)), "K-GT-Dwrong", "M_seen")
    assert c["verdict"]["verdict"] == "weak"


def test_episodes_without_a_first_event_are_left_out_of_the_pairs_and_counted():
    rows = rows_for("M_seen")
    rows[1]["plan"]["first_event_pose"] = None
    e = s6.paired_error(rows, "K-GT-Dwrong", "M_seen", "closing_err_deg")
    assert e["pairs"] == N - 1 and e["no_first_event"] == {"K-GT-Dwrong": 1, "K-GT": 0}


def test_no_pairs_is_undetermined():
    rows = [row("K-GT", "M_seen", i, 0) for i in range(5)] + [row("K-GT-Dwrong", "M_seen", i, 0) for i in range(5)]
    assert s6.compare(rows, "K-GT-Dwrong", "M_seen")["verdict"]["verdict"] == "undetermined"


def test_pairing_counts_a_seed_mismatch():
    rows = rows_for("M_seen")
    rows[1]["seed"] = 7
    p = s6.pairing(rows, "K-GT-Dwrong", "M_seen")
    assert p["mismatched"] == [0] and p["paired"] == N


def test_summary_has_every_group_and_cell():
    rows = rows_for("M_seen") + rows_for("M_tall_thin") + rows_for("M_seen", group="K-GT-Dnone")[1::2]
    summary = s6.summary([r for r in rows])
    assert set(summary["compare"]) == set(s6.GROUPS) and summary["headline_cell"] == "M_seen"


# ---- the audit of the plan vectors ----------------------------------------------------------------------------------
def vec(approach, closing):
    return [0.1] * 6 + list(approach) + list(closing) + [0.0] * 6


def test_audit_accepts_a_90_degree_turn_and_flags_a_changed_other_slice():
    made = vec((1, 0, 0), (0, 0, 1))
    sent = vec((0, 1, 0), (0, 0, 1))
    sent[12:] = made[12:]
    good = s6.audit_queries([{"plan": sent, "plan_unedited": made}], "wrong")
    assert good["approach_deg"] == [pytest.approx(90.0)]
    assert not good["ok"]  # the closing line was left unturned (0 deg): an edit that did not edit is not ok
    sent[9:12] = [1, 0, 0]
    good = s6.audit_queries([{"plan": sent, "plan_unedited": made}], "wrong")
    assert good["ok"] and good["closing_deg"] == [pytest.approx(90.0)]
    sent[0] = 0.5
    assert not s6.audit_queries([{"plan": sent, "plan_unedited": made}], "wrong")["ok"]


def test_audit_none_needs_zero_fields_and_an_edit_record():
    made = vec((1, 0, 0), (0, 1, 0))
    sent = vec((0, 0, 0), (0, 0, 0))
    assert s6.audit_queries([{"plan": sent, "plan_unedited": made}], "none")["ok"]
    assert not s6.audit_queries([{"plan": made}], "none")["ok"]
    assert not s6.audit_queries([{"plan": made, "plan_unedited": made}], "none")["ok"]
    assert math.isclose(s6._angle_deg((1, 0, 0), (0, 1, 0), False), 90.0)
