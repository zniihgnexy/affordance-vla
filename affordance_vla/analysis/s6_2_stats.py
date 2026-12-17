"""The S6-2 numbers (AFFO-83): does the closed-loop policy use the plan's direction? Standard library only.

PRE-REGISTERED (committed before the first evaluation job of K-GT-Dwrong / K-GT-Dnone started in the queue's status.tsv). After that,
additions only; a change to a rule below is a new, named version next to this one and the record says what changed and why.
Every statistic is AFFO-66's (`s5_1_stats`, unchanged), applied to two new groups on the same seeds as K-GT.

Groups. `K-GT` is AFFO-66's (not rerun). `K-GT-Dwrong`: the plan's `approach` and closing line turned 90 degrees about the world
vertical axis. `K-GT-Dnone`: `approach` and closing line zeroed (what the S3-1 `keep` switch leaves of a slice it does not keep).
Everything else of the plan, the policy, the scenes, seeds, chunking and clients are K-GT's. Cells `M_seen`, `M_tall_thin`, 60 episodes.

Paired statistics, for D in (Dwrong, Dnone) against K-GT, per cell, over the episode indices both groups have:
* `success`: success(D) - success(K-GT) in points; 95 % interval by the paired bootstrap (`s5_1_stats.paired_difference`: 10000
  resamples of the indices, `random.Random(20261210)`).
* `closing_deg`, `approach_deg`: per episode, the error at the first event (`plan.first_event_pose.closing_err_deg` / `approach_err_deg`:
  degrees between the gripper's closing line / its motion over the last 10 steps and the TRUE label's, never the edited one). Only
  indices where both groups have a first event enter; the statistic is the MEDIAN of the paired differences err(D) - err(K-GT), its
  interval the percentile interval (2.5 / 97.5, nearest rank) of the same statistic over the same resamples of those indices. The number
  of pairs and the number of episodes without a first event of each group are reported next to it.
* also reported, not decisive: first event within 5 cm of the true contact point (episodes), the four-class attribution (`s5_1_stats`).

Verdict on D-wrong, per cell (issue text: the closing-line clause is stated for `M_seen`, which is the headline; `M_tall_thin` gets the
same rule and is reported next to it; if the two disagree both are reported and the headline is `M_seen`'s):
* "used" (the policy uses the direction): the median closing-line change is at least USED_DEG (15 deg) in size and its interval
  excludes 0, OR the success change is at least USED_POINTS (10 points) in size and its interval excludes 0. Size is the absolute
  value (a drop of 10 points counts as much as a rise).
* "not used": the median changes of both closing line and approach direction are below NOT_USED_DEG (5 deg) in size, both intervals lie
  inside +-NOT_USED_CI_DEG (10 deg), AND the success interval contains 0.
* "weak": everything else.
The same rule gives D-none's verdict. A verdict is "undetermined" when either direction error has no pairs.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from affordance_vla.analysis import s5_1_stats as st

REF = "K-GT"
GROUPS = ("K-GT-Dwrong", "K-GT-Dnone")
CELLS = (st.SEEN_CELL, st.MAIN_CELL)
HEADLINE_CELL = st.SEEN_CELL
USED_DEG, USED_POINTS = 15.0, 0.10
NOT_USED_DEG, NOT_USED_CI_DEG = 5.0, 10.0
KEYS = {"closing_deg": "closing_err_deg", "approach_deg": "approach_err_deg"}
ZERO = 1e-9

Rows = Sequence[dict]


def _error(row: dict, key: str) -> float | None:
    return (((row.get("plan") or {}).get("first_event_pose")) or {}).get(key)


def _by_index(rows: Rows, group: str, cell: str) -> dict[int, dict]:
    return {r["index"]: r for r in rows if r.get("group") == group and r["condition"] == cell}


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def paired_error(rows: Rows, group: str, cell: str, key: str, ref: str = REF) -> dict[str, Any]:
    """Median over the indices of err(group) - err(ref) (degrees) with its bootstrap interval; see the module doc."""
    a, b = _by_index(rows, group, cell), _by_index(rows, ref, cell)
    both = sorted(set(a) & set(b))
    diff = {i: _error(a[i], key) - _error(b[i], key) for i in both if _error(a[i], key) is not None and _error(b[i], key) is not None}
    out = {"episodes": len(both), "pairs": len(diff), "no_first_event": {group: sum(_error(a[i], key) is None for i in both),
                                                                       ref: sum(_error(b[i], key) is None for i in both)}}
    if not diff:
        return out
    indices = sorted(diff)
    boots = [_median([diff[i] for i in sample]) for sample in st.resamples(indices)]
    return out | {"median_deg": _median(list(diff.values())), "mean_deg": sum(diff.values()) / len(diff), "ci95": st.interval(boots),
                  "median_group_deg": _median([_error(a[i], key) for i in indices]),
                  "median_ref_deg": _median([_error(b[i], key) for i in indices])}


def verdict(closing: dict, approach: dict, success: dict) -> dict[str, Any]:
    """"used" / "not used" / "weak" / "undetermined" by the rule in the module doc, with the clauses that decided it."""
    if "median_deg" not in closing or "median_deg" not in approach or not success.get("pairs"):
        return {"verdict": "undetermined", "reason": "a direction error has no pairs"}
    c_lo, c_hi = closing["ci95"]
    a_lo, a_hi = approach["ci95"]
    s_lo, s_hi = (100 * v for v in success["ci95"])
    s_diff = 100 * success["difference"]
    closing_used = abs(closing["median_deg"]) >= USED_DEG and (c_lo > 0 or c_hi < 0)
    success_used = abs(s_diff) >= 100 * USED_POINTS and (s_lo > 0 or s_hi < 0)
    not_used = (abs(closing["median_deg"]) < NOT_USED_DEG and abs(approach["median_deg"]) < NOT_USED_DEG
                and max(abs(c_lo), abs(c_hi), abs(a_lo), abs(a_hi)) <= NOT_USED_CI_DEG and s_lo <= 0 <= s_hi)
    label = "used" if closing_used or success_used else "not used" if not_used else "weak"
    return {"verdict": label, "closing_clause": closing_used, "success_clause": success_used, "not_used_clause": not_used}


def compare(rows: Rows, group: str, cell: str) -> dict[str, Any]:
    closing, approach = (paired_error(rows, group, cell, key) for key in KEYS.values())
    success = st.paired_difference(rows, group, REF, cell)
    return {"success": success, "closing_deg": closing, "approach_deg": approach, "verdict": verdict(closing, approach, success)}


def per_group(rows: Rows, group: str, cell: str) -> dict[str, Any]:
    return {"rate": st.rate(rows, group, cell), "errors": st.errors(rows, group, cell), "attribution": st.attribution(rows, group, cell)}


def pairing(rows: Rows, group: str, cell: str, ref: str = REF) -> dict[str, Any]:
    """Seed and built scene of every episode against the reference's: mismatches must be 0, missing indices are counted."""
    a, b = _by_index(rows, group, cell), _by_index(rows, ref, cell)
    both = sorted(set(a) & set(b))
    bad = [i for i in both if a[i].get("seed") != b[i].get("seed") or a[i].get("built") != b[i].get("built")]
    return {"episodes": len(a), "paired": len(both), "mismatched": bad, "only_group": sorted(set(a) - set(b)), "only_ref": sorted(set(b) - set(a))}


def summary(rows: Rows) -> dict[str, Any]:
    """Everything of the issue's report, from the episode rows alone."""
    return {"rates": {g: {c: st.rate(rows, g, c) for c in CELLS} for g in (REF, *GROUPS)},
            "groups": {g: {c: per_group(rows, g, c) for c in CELLS} for g in (REF, *GROUPS)},
            "compare": {g: {c: compare(rows, g, c) for c in CELLS} for g in GROUPS},
            "pairing": {g: {c: pairing(rows, g, c) for c in CELLS} for g in GROUPS},
            "headline_cell": HEADLINE_CELL,
            "bootstrap": {"resamples": st.BOOTSTRAPS, "seed": st.BOOTSTRAP_SEED}}


# ---- the plan vectors the policy was given (replay/<cell>/<task>_<index>/episode.json `plan_queries`) --------------------------
APPROACH, CLOSING = slice(6, 9), slice(9, 12)


def _norm(v: Sequence[float]) -> float:
    return sum(x * x for x in v) ** 0.5


def _angle_deg(a: Sequence[float], b: Sequence[float], undirected: bool) -> float:
    import math

    cos = sum(x * y for x, y in zip(a, b)) / (_norm(a) * _norm(b))
    return math.degrees(math.acos(max(-1.0, min(1.0, abs(cos) if undirected else cos))))


def audit_queries(queries: Sequence[dict], edit: str) -> dict[str, Any]:
    """What the edit did across the plan queries of one episode: `plan` is what the policy got, `plan_unedited` what the oracle made.

    Counts the queries, those where a direction field was given (norm >= 0.5), the ones where only the two direction fields differ
    (`only_fields_differ`), the largest difference elsewhere, and for the given fields the angle turned (wrong) / whether it is zero
    (none). `ok` is True when every query is consistent with the edit's definition."""
    out = {"queries": len(queries), "edited": 0, "outside_max_abs": 0.0, "approach_deg": [], "closing_deg": [], "ok": True}
    for q in queries:
        sent, made = q["plan"], q.get("plan_unedited")
        if made is None:  # a query without the oracle's vector was not edited: the run did not do what it was set up to do
            out["ok"] = False
            continue
        outside = [abs(x - y) for k, (x, y) in enumerate(zip(sent, made)) if not (6 <= k < 12)]
        out["outside_max_abs"] = max(out["outside_max_abs"], max(outside))
        given = _norm(made[APPROACH]) >= 0.5 or _norm(made[CLOSING]) >= 0.5
        out["edited"] += given
        for name, sl, undirected in (("approach_deg", APPROACH, False), ("closing_deg", CLOSING, True)):
            if _norm(made[sl]) < 0.5:
                out["ok"] = out["ok"] and _norm(sent[sl]) < ZERO
            elif edit == "none":
                out["ok"] = out["ok"] and _norm(sent[sl]) < ZERO
            else:
                turned = _angle_deg(made[sl], sent[sl], undirected)
                out[name].append(turned)
                out["ok"] = out["ok"] and _norm(sent[sl]) > 0.5 and turned > ZERO
    out["ok"] = out["ok"] and out["outside_max_abs"] == 0.0 and (out["edited"] > 0)
    return out
