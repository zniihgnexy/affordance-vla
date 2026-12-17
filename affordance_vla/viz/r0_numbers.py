"""R0 review: the numbers the member's checklist (review standard, section 6) is read against, computed from the bundle so
that the text of the notebook and the pictures cannot disagree. Every number is a count over the 80 episodes of S3-2
(map plan, F 4k) unless it says otherwise; direction errors are those of the SELECTED candidate against the oracle's.
"""

from __future__ import annotations

from affordance_vla.viz.r0_data import CONTACT_FAR_CM, CONTACT_OK_CM, Bundle

DIRECTION_OK_DEG = 20.0  # AFFO-15's line for the closing axis (review standard, item 5)
FOLLOW_CM = 5.0


def summary_numbers(b: Bundle) -> dict:
    eps = b.episodes()
    sel = [e for e in eps if e.selected is not None]
    errs = [e.errors for e in sel]
    wrong = [e for e in eps if e.row["class"] == "map_wrong"]
    d5 = [e.pred["plan"].get("first_event_to_pred_m") for e in eps]
    return {
        "n": len(eps),
        "success_map": sum(e.row["success_map_plan"] for e in eps),
        "success_true": sum(e.row["success_true_plan"] for e in eps),
        "only_map": sum(e.row["success_map_plan"] and not e.row["success_true_plan"] for e in eps),
        "only_true": sum(e.row["success_true_plan"] and not e.row["success_map_plan"] for e in eps),
        "frame_match": sum(e.row["frame_match"] for e in eps),
        "hit": sum(1 for e in sel if e.errors["contact_cm"] <= CONTACT_OK_CM),
        "position_off": sum(1 for e in sel if CONTACT_OK_CM < e.errors["contact_cm"] <= CONTACT_FAR_CM),
        "wrong_target": sum(1 for e in sel if e.errors["contact_cm"] > CONTACT_FAR_CM),
        "closing_ok": sum(1 for x in errs if x["closing_deg"] <= DIRECTION_OK_DEG),
        "approach_ok": sum(1 for x in errs if x["approach_deg"] <= DIRECTION_OK_DEG),
        "closing_ok_among_hit": sum(
            1 for e in sel if e.errors["contact_cm"] <= CONTACT_OK_CM and e.errors["closing_deg"] <= DIRECTION_OK_DEG
        ),
        "followed_5cm": sum(1 for d in d5 if d is not None and 100 * d <= FOLLOW_CM),
        "wrong_right_place_listed": sum(1 for e in wrong if e.correct_in_candidates),
        "wrong_n": len(wrong),
        "classes": {
            c: sum(1 for e in eps if e.row["class"] == c)
            for c in ("map_wrong", "not_followed", "followed_failed", "success")
        },
        "other": 0,
    }


MM_LIMIT = 1.0  # the acceptance line of AFFO-65: decoded again, candidates and selected contact within 1 mm


def map_check(row: dict) -> dict:
    """One `compare.json` row of `r0_recompute_maps.py` as the per-episode check kept in the bundle's table: the maps of an
    episode are drawn only when `ok` (same candidates, same selected one, selected contact within 1 mm of the plan)."""
    d = row["chosen_point_diff_mm"]
    ok = bool(row["same_count"] and row["same_chosen"] and d is not None and d <= MM_LIMIT)
    return {
        "ok": ok,
        "same_count": bool(row["same_count"]),
        "same_chosen": bool(row["same_chosen"]),
        "n_candidates": row["n_candidates"],
        "n_saved": row["n_saved"],
        "chosen_point_diff_mm": d,
        "max_point_diff_mm": row["max_point_diff_mm"],
    }


def consistency_stats(rows: list[dict]) -> dict:
    """The recomputed decode against the saved one (`compare.json` rows of `r0_recompute_maps.py`), in counts."""
    chosen = sorted(
        r["chosen_point_diff_mm"] for r in rows if r["same_chosen"] and r["chosen_point_diff_mm"] is not None
    )
    return {
        "n": len(rows),
        "same_count": sum(r["same_count"] for r in rows),
        "same_chosen": sum(r["same_chosen"] for r in rows),
        "chosen_within_1mm": sum(1 for d in chosen if d <= MM_LIMIT),
        "all_within_1mm": sum(
            1 for r in rows if r["same_count"] and r["same_chosen"] and r["max_point_diff_mm"] <= MM_LIMIT
        ),
        "chosen_median_mm": chosen[len(chosen) // 2] if chosen else None,
        "chosen_p90_mm": chosen[int(0.9 * len(chosen))] if chosen else None,
        "chosen_max_mm": chosen[-1] if chosen else None,
        "seconds_per_episode": sum(r["seconds"] for r in rows) / max(len(rows), 1),
    }
