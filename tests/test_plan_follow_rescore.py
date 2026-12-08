"""Q1 re-score (AFFO-53): synthetic episodes with known answers."""
import numpy as np
import pytest

from affordance_vla.analysis.plan_follow_rescore import (
    bootstrap_mean,
    difference_of_means,
    episode_metrics,
    paired_displacement,
    reference_queries,
    stalled,
    summarise_model,
)

TRUE_C = np.array([0.4, 0.0, 0.1])
SHIFT = np.array([0.0, 0.1, 0.0])  # the moved contact is 10 cm along +y
RADII = (0.03, 0.05)


def row(given, path, event_step=None, d_true=None, d_moved=None, index=0, task="OpenDrawer", success=False):
    trace = [[8 * k, *p, 0.04] for k, p in enumerate(path)]
    event = event_step is not None
    plan = {"given": given, "first_event": "touch" if event else None, "first_event_step": event_step,
            "distance_to_true": d_true, "distance_to_moved": d_moved, "first_part_is_target": True if event else None}
    return {"task": task, "condition": "A", "index": index, "plan_given": given, "plan": plan, "trace": trace,
            "success": success, "steps": 8 * len(path)}


def line(start, end, n):
    return [tuple(np.array(start) + (np.array(end) - np.array(start)) * k / (n - 1)) for k in range(n)]


def test_a_run_that_ends_on_the_moved_contact_followed_it():
    r = row("moved", line([0.2, 0, 0.3], TRUE_C + SHIFT, 12), event_step=80, d_true=0.10, d_moved=0.01)
    m = episode_metrics(r, TRUE_C, SHIFT, RADII)
    assert m["outcome_3"] == "followed" and m["outcome_5"] == "followed"
    assert m["closest_moved"] < 1e-9 and m["closest_target"] < 1e-9
    assert m["final_along_shift"] == pytest.approx(0.1)


def test_going_to_the_original_contact_is_counted_as_original_and_no_event_as_none():
    orig = row("moved", line([0.2, 0, 0.3], TRUE_C, 12), event_step=80, d_true=0.02, d_moved=0.11)
    assert episode_metrics(orig, TRUE_C, SHIFT, RADII)["outcome_3"] == "original"
    none = row("moved", line([0.2, 0, 0.3], [0.2, 0.0, 0.3], 12))
    m = episode_metrics(none, TRUE_C, SHIFT, RADII)
    assert m["outcome_3"] == "none" and m["event"] is False


def test_a_true_plan_run_follows_when_it_reaches_the_true_contact_and_radii_differ():
    r = row("true", line([0.2, 0, 0.3], TRUE_C, 12), event_step=80, d_true=0.04, d_moved=0.12)
    m = episode_metrics(r, TRUE_C, SHIFT, RADII)
    assert m["outcome_3"] == "elsewhere" and m["outcome_5"] == "followed"


def test_stall_means_little_path_over_the_last_40_percent():
    still = np.array(line([0.2, 0, 0.3], [0.3, 0, 0.3], 10) + [(0.3, 0, 0.3)] * 10)
    moving = np.array(line([0.2, 0, 0.3], [0.9, 0, 0.3], 20))
    assert stalled(still) and not stalled(moving)


def test_paired_displacement_is_one_when_the_moved_run_goes_the_full_shift():
    a = row("true", line([0.2, 0, 0.3], TRUE_C, 12), event_step=80)
    b = row("moved", line([0.2, 0, 0.3], TRUE_C + SHIFT, 12), event_step=80)
    out = paired_displacement(a, b, SHIFT, 0.10, ref_query=10)
    assert out["f"] == pytest.approx(10 / 11) and out["f_final"] == pytest.approx(1.0)
    assert out["f_peak"] == pytest.approx(10 / 11)
    same = paired_displacement(a, a, SHIFT, 0.10, ref_query=10)
    assert same["f"] == 0.0 and same["f_peak"] == 0.0


def test_reference_query_falls_back_to_the_median_of_the_task():
    a = row("true", line([0, 0, 0], [1, 0, 0], 5), event_step=64, index=0)
    b = row("true", line([0, 0, 0], [1, 0, 0], 5), event_step=96, index=1)
    c = row("true", line([0, 0, 0], [1, 0, 0], 5), index=2)
    refs = reference_queries([a, b, c])
    assert refs[("OpenDrawer", "A", 0)] == 8 and refs[("OpenDrawer", "A", 1)] == 12
    assert refs[("OpenDrawer", "A", 2)] == 10


def test_summarise_counts_every_episode_and_pairs_the_runs():
    contacts, rows = {}, []
    for i in range(4):
        contacts[("OpenDrawer", "A", i)] = {"contact": TRUE_C.tolist(), "shift": SHIFT.tolist()}
        rows.append(row("true", line([0.2, 0, 0.3], TRUE_C, 12), event_step=80, d_true=0.01, d_moved=0.1, index=i))
        if i < 2:   # follows
            rows.append(row("moved", line([0.2, 0, 0.3], TRUE_C + SHIFT, 12), 80, 0.1, 0.01, index=i))
        else:       # no event at all
            rows.append(row("moved", line([0.2, 0, 0.3], [0.25, 0, 0.3], 12), index=i))
    out = summarise_model(rows, contacts, RADII, 0.10, n_boot=50, seed=0)
    cell = out["given"]["moved"]["all"]
    assert cell["n"] == 4 and cell["event_rate"] == 0.5
    assert cell["outcome_3"]["counts"] == {"followed": 2, "original": 0, "elsewhere": 0, "none": 2}
    assert cell["outcome_3"]["followed"]["share"] == 0.5   # the no-event episodes stay in the denominator
    assert out["f"]["all"]["f"]["n"] == 4
    assert out["given"]["true"]["all"]["outcome_3"]["followed"]["share"] == 1.0


def test_bootstrap_and_difference_helpers():
    out = bootstrap_mean([1.0] * 50, 100, 0)
    assert out["mean"] == 1.0 and out["low"] == 1.0 and out["n"] == 50
    assert np.isnan(bootstrap_mean([], 10, 0)["mean"])
    d = difference_of_means({(1,): 2.0, (2,): 4.0, (3,): 9.0}, {(1,): 1.0, (2,): 1.0}, 50, 0)
    assert d["mean"] == 2.0 and d["n"] == 2
