"""The S5-1 numbers (AFFO-66): paired differences, bootstrap, pass lines, errors, failure attribution, episode selection.

PRE-REGISTERED (committed before the first evaluation job started in the queue's status.tsv). After that, additions only; a
change to a rule below is a new, named version next to this one and the record says what changed and why. Standard library
only, so any reader can recompute section 6 of the issue from the `episodes.jsonl` files with this file alone.

Rows are the episode records of `<eval>/<group>/episodes.jsonl` (`group`, `condition` = cell label such as `M_tall_thin`,
`index`, `success`, `plan` = the feed's result). Every group meets the same seeds in a cell (S4-0's), so episode `index` of two
groups is a pair, and episode `index` of two cells of the same group shares the kitchen and robot pose.

Rules
-----
* Success rate of a (group, cell): successes / episodes. Paired difference `a - b` in a cell: the mean over indices both
  have of success(a) - success(b), in points (x100).
* Bootstrap: indices are resampled with replacement, BOOTSTRAPS times, with `random.Random(BOOTSTRAP_SEED)`; every
  statistic of one resample uses the same drawn indices (members of a pair, and cells of a gap, move together). 95 %
  interval = the 2.5 and 97.5 percentiles (nearest rank on the sorted resample values).
* Pass line 1: K-GT - C0 on `M_tall_thin` >= +10 points and the interval excludes 0; also reported: gap(g) = rate(g, M_seen)
  - rate(g, M_tall_thin) for K-GT and for C0, and gap(K-GT) - gap(C0), each with an interval.
* Pass line 2: K-GT - I-GT on `M_tall_thin` > 0 with an interval that excludes 0.
* Pass line 3: retained = (K-Pred - C0) / (K-GT - C0) on `M_tall_thin`, passes at >= 0.5 (the point estimate); the interval comes
  from the resamples in which K-GT - C0 > 0 (their share is reported); when the point estimate's denominator is <= 0 the ratio is
  not defined and is written so. The same is reported on `M_seen` (secondary).
* Contact error: of the plan's record, distance (cm) from the contact the policy was given (I-GT, K-GT: the label's centre;
  K-Pred: the map's selected contact) to the true contact point on the handle (the label's surface point), at the episode start;
  of the behaviour, distance (cm) from the gripper at the first event (first close command for the mug, first finger contact
  with the handle for the drawer) to the same true point. Direction errors are `first_event_pose` (S3-1's record_pose): degrees
  between the gripper's motion over the last 10 steps / its closing line and the label's approach / closing line.
* Attribution (standard v1 section 2 G; one class per episode, thresholds in metres):
  1. `record_wrong` (plan groups only): no record (K-Pred, the map found nothing: sub-class `nothing decoded`), or the record's
     contact more than RECORD_M (3 cm) from the true point. Sub-classes for K-Pred: `wrong target` (> TARGET_M, 10 cm) and
     `position off` (3-10 cm).
  2. `not_followed`: the record is right (C0: no record) but the first event is more than FOLLOW_M (5 cm) from the true point, or
     there was none.
  3. `followed_failed`: the first event is within 5 cm of the true point and the episode did not succeed.
  4. `success`.
  `other` is kept for what the tree cannot place (an episode without a plan result); its reason is written. A success inside a
  class is counted in `success_by_class`; the class of a successful episode is still the tree's (a wrong record can succeed).
  C0 has two classes only: `not_followed` and `followed_failed` (and `success`).
* K-Pred pick: hit (<= 3 cm) / position off (3-10 cm) / wrong target (> 10 cm) / nothing decoded, from the record's contact
  to the true point; S3-2's reference is 14/80 hits.
* Episode selection for the review pack (the rule of standard v1 section 4, written before the results): per cell, the first
  SELECT_FIRST (2) indices in index order, then up to SELECT_DISAGREE (2) indices where the groups present disagree, K-GT
  success with C0 failure first, then any other disagreement, each in index order; at most 4 per cell; the same indices for
  every group of the cell. Cells where a class (success / failure) is missing among the selected say so.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any, Callable

BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 20261210
PASS_DELTA = 0.10          # line 1: K-GT - C0 on M_tall_thin, as a fraction
PASS_RETAIN = 0.5          # line 3
RECORD_M, TARGET_M, FOLLOW_M = 0.03, 0.10, 0.05
SELECT_FIRST, SELECT_DISAGREE = 2, 2
MAIN_CELL, SEEN_CELL = "M_tall_thin", "M_seen"
GROUPS = ("C0", "I-GT", "K-GT", "K-Pred")
CLASSES = ("record_wrong", "not_followed", "followed_failed", "success", "other")
PICKS = ("hit", "position off", "wrong target", "nothing decoded")
S3_2_HITS = (14, 80)       # the S3-2 reference for the pick (hit / episodes)

Rows = Sequence[dict]


# ---- outcomes and the bootstrap ---------------------------------------------------------------------------------------
def outcomes(rows: Iterable[dict], group: str, cell: str) -> dict[int, int]:
    return {r["index"]: int(bool(r["success"])) for r in rows if r.get("group") == group and r["condition"] == cell}


def rate(rows: Rows, group: str, cell: str) -> dict[str, Any]:
    got = outcomes(rows, group, cell)
    wins, n = sum(got.values()), len(got)
    return {"n": n, "wins": wins, "rate": wins / n if n else None}


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (q in [0, 100]) of an ascending list."""
    k = min(len(sorted_values) - 1, max(0, math.ceil(q / 100 * len(sorted_values)) - 1))
    return sorted_values[k]


def resamples(indices: Sequence[int], count: int = BOOTSTRAPS, seed: int = BOOTSTRAP_SEED) -> list[list[int]]:
    """`count` samples with replacement of `indices`, the same for every statistic that asks with the same arguments."""
    rng = random.Random(seed)
    pool = list(indices)
    return [[pool[rng.randrange(len(pool))] for _ in pool] for _ in range(count)]


def interval(values: Sequence[float]) -> list[float] | None:
    if not values:
        return None
    ordered = sorted(values)
    return [percentile(ordered, 2.5), percentile(ordered, 97.5)]


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def paired_difference(rows: Rows, a: str, b: str, cell: str) -> dict[str, Any]:
    """`a - b` in `cell` over the indices both have: point, interval (fractions), discordant counts."""
    ya, yb = outcomes(rows, a, cell), outcomes(rows, b, cell)
    common = sorted(set(ya) & set(yb))
    if not common:
        return {"pairs": 0}
    diff = {i: ya[i] - yb[i] for i in common}
    boots = [_mean([diff[i] for i in s]) for s in resamples(common)]
    return {"pairs": len(common), "difference": _mean(list(diff.values())), "ci95": interval(boots),
            "a_only": sum(d == 1 for d in diff.values()), "b_only": sum(d == -1 for d in diff.values()),
            "both": sum(ya[i] and yb[i] for i in common), "neither": sum(not ya[i] and not yb[i] for i in common)}


def gap(rows: Rows, group: str, seen: str = SEEN_CELL, cell: str = MAIN_CELL) -> dict[str, Any]:
    """rate(group, seen) - rate(group, cell) over the indices of both cells."""
    ys, yc = outcomes(rows, group, seen), outcomes(rows, group, cell)
    common = sorted(set(ys) & set(yc))
    if not common:
        return {"pairs": 0}
    d = {i: ys[i] - yc[i] for i in common}
    return {"pairs": len(common), "gap": _mean(list(d.values())), "ci95": interval([_mean([d[i] for i in s]) for s in resamples(common)])}


def gap_difference(rows: Rows, a: str, b: str, seen: str = SEEN_CELL, cell: str = MAIN_CELL) -> dict[str, Any]:
    """gap(a) - gap(b) (negative: a's drop on `cell` is smaller), the indices of the four series together."""
    series = [outcomes(rows, g, c) for g in (a, b) for c in (seen, cell)]
    common = sorted(set.intersection(*(set(s) for s in series)))
    if not common:
        return {"pairs": 0}
    sa, ca, sb, cb = series
    d = {i: (sa[i] - ca[i]) - (sb[i] - cb[i]) for i in common}
    return {"pairs": len(common), "gap_difference": _mean(list(d.values())),
            "ci95": interval([_mean([d[i] for i in s]) for s in resamples(common)])}


def retained_gain(rows: Rows, pred: str, gt: str, ref: str, cell: str) -> dict[str, Any]:
    """(pred - ref) / (gt - ref): the share of the ground-truth plan's gain the predicted plan keeps."""
    yp, yg, yr = (outcomes(rows, g, cell) for g in (pred, gt, ref))
    common = sorted(set(yp) & set(yg) & set(yr))
    if not common:
        return {"pairs": 0}
    num = _mean([yp[i] - yr[i] for i in common])
    den = _mean([yg[i] - yr[i] for i in common])
    values, valid = [], 0
    for s in resamples(common):
        d = _mean([yg[i] - yr[i] for i in s])
        if d > 0:
            valid += 1
            values.append(_mean([yp[i] - yr[i] for i in s]) / d)
    return {"pairs": len(common), "pred_minus_ref": num, "gt_minus_ref": den,
            "retained": num / den if den > 0 else None,
            "defined": den > 0, "ci95": interval(values) if den > 0 else None,
            "ci_share_of_resamples": valid / BOOTSTRAPS}


def pass_lines(rows: Rows) -> dict[str, Any]:
    d1 = paired_difference(rows, "K-GT", "C0", MAIN_CELL)
    d2 = paired_difference(rows, "K-GT", "I-GT", MAIN_CELL)
    r3 = retained_gain(rows, "K-Pred", "K-GT", "C0", MAIN_CELL)

    def excludes_zero(ci: list[float] | None, sign: int) -> bool:
        return ci is not None and (ci[0] > 0 if sign > 0 else ci[1] < 0)

    line1 = bool(d1.get("pairs")) and d1["difference"] >= PASS_DELTA and excludes_zero(d1["ci95"], 1)
    line2 = bool(d2.get("pairs")) and d2["difference"] > 0 and excludes_zero(d2["ci95"], 1)
    line3 = bool(r3.get("pairs")) and r3.get("retained") is not None and r3["retained"] >= PASS_RETAIN
    return {"line1_k_gt_minus_c0": {**d1, "passes": line1},
            "line1_gap_k_gt": gap(rows, "K-GT"), "line1_gap_c0": gap(rows, "C0"),
            "line1_gap_difference": gap_difference(rows, "K-GT", "C0"),
            "line2_k_gt_minus_i_gt": {**d2, "passes": line2},
            "line3_retained_main": {**r3, "passes": line3},
            "line3_retained_seen": retained_gain(rows, "K-Pred", "K-GT", "C0", SEEN_CELL)}


# ---- errors -----------------------------------------------------------------------------------------------------------
def _dist(a: Sequence[float] | None, b: Sequence[float] | None) -> float | None:
    if a is None or b is None:
        return None
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def record_contact_m(row: dict) -> float | None:
    """Distance from the contact the policy was given to the true point on the handle, at the episode start (None for C0 and
    for a map that found nothing)."""
    plan = row.get("plan") or {}
    start = plan.get("start") or {}
    if row.get("group") == "C0":
        return None
    given = plan.get("pred_contact_world") if row.get("group") == "K-Pred" else start.get("centre_world")
    return _dist(given, start.get("point_world"))


def first_event_m(row: dict) -> float | None:
    return (row.get("plan") or {}).get("first_event_to_point_m")


def pick_class(row: dict) -> str | None:
    if row.get("group") != "K-Pred":
        return None
    err = record_contact_m(row)
    if err is None:
        return "nothing decoded"
    return "hit" if err <= RECORD_M else "position off" if err <= TARGET_M else "wrong target"


def classify(row: dict) -> tuple[str, str | None]:
    """(class, sub-class or the reason for `other`) of one episode, by the tree in the module docstring."""
    if row.get("plan") is None:
        return "other", "no plan result in the record"
    if row["group"] != "C0":
        pick = pick_class(row) if row["group"] == "K-Pred" else None
        err = record_contact_m(row)
        if pick == "nothing decoded":
            return "record_wrong", "nothing decoded"
        if err is None:
            return "other", "no start record for the plan's contact"
        if err > RECORD_M:
            return "record_wrong", pick if pick else "position off" if err <= TARGET_M else "wrong target"
    moved = first_event_m(row)
    if moved is None or moved > FOLLOW_M:
        return "not_followed", None
    return ("success", None) if row["success"] else ("followed_failed", None)


def attribution(rows: Rows, group: str, cell: str) -> dict[str, Any]:
    mine = [r for r in rows if r.get("group") == group and r["condition"] == cell]
    cls = [classify(r) for r in mine]
    counts, sub = Counter(c for c, _ in cls), Counter(f"{c}:{s}" for c, s in cls if s)
    wins = Counter(c for (c, _), r in zip(cls, mine) if r["success"])
    return {"n": len(mine), "classes": {k: counts.get(k, 0) for k in CLASSES}, "sub": dict(sub),
            "success_by_class": {k: [wins.get(k, 0), counts.get(k, 0)] for k in CLASSES if counts.get(k, 0)}}


def _summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    ordered = sorted(values)
    mid = len(ordered) // 2
    median = ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2
    return {"n": len(ordered), "median": median, "mean": _mean(ordered)}


def errors(rows: Rows, group: str, cell: str) -> dict[str, Any]:
    """Contact and direction errors of a (group, cell): contact in cm; directions in degrees, share within 20 degrees."""
    mine = [r for r in rows if r.get("group") == group and r["condition"] == cell]

    def pick(f: Callable[[dict], float | None], scale: float = 1.0) -> list[float]:
        return [v * scale for r in mine if (v := f(r)) is not None]

    def pose(key: str) -> list[float]:
        return pick(lambda r: ((r.get("plan") or {}).get("first_event_pose") or {}).get(key))

    out = {"record_contact_cm": _summary(pick(record_contact_m, 100)), "first_event_cm": _summary(pick(first_event_m, 100)),
           "approach_deg": _summary(pose("approach_err_deg")), "closing_deg": _summary(pose("closing_err_deg"))}
    for key in ("approach_deg", "closing_deg"):
        values = pose(key.replace("_deg", "_err_deg"))
        out[key]["within_20"] = sum(v <= 20 for v in values) / len(values) if values else None
    out["first_event_within_5cm"] = _share(pick(first_event_m, 100), 5, len(mine))
    out["first_event_within_3cm"] = _share(pick(first_event_m, 100), 3, len(mine))
    return out


def _share(values: list[float], limit: float, n: int) -> dict[str, Any]:
    return {"count": sum(v <= limit for v in values), "of": n}


def pick_table(rows: Rows, cell: str) -> dict[str, Any]:
    mine = [r for r in rows if r.get("group") == "K-Pred" and r["condition"] == cell]
    counts = Counter(pick_class(r) for r in mine)
    return {"n": len(mine), **{k: counts.get(k, 0) for k in PICKS}, "s3_2_hits": list(S3_2_HITS),
            "frame_mismatch": sum(not _frame_ok(r) for r in mine)}


def _frame_ok(row: dict) -> bool:
    match = (row.get("plan") or {}).get("frame_match") or {}
    return bool(match.get("base_body")) and bool(match.get("pixels"))


# ---- the review pack's episode selection ------------------------------------------------------------------------------
def select_episodes(rows: Rows, cell: str, groups: Sequence[str] = GROUPS) -> dict[str, Any]:
    """The indices of the review pack for `cell`: the first two in index order, then up to two where the groups disagree."""
    by_group = {g: outcomes(rows, g, cell) for g in groups}
    by_group = {g: o for g, o in by_group.items() if o}
    if not by_group:
        return {"cell": cell, "indices": [], "reason": {}}
    common = sorted(set.intersection(*(set(o) for o in by_group.values())))
    chosen = {i: "first" for i in common[:SELECT_FIRST]}
    ref, gt = by_group.get("C0", {}), by_group.get("K-GT", {})
    kgt_wins = [i for i in common if gt.get(i) == 1 and ref.get(i) == 0]
    others = [i for i in common if len({o[i] for o in by_group.values()}) > 1 and i not in kgt_wins]
    ordered = [(i, "k_gt_success_c0_fail") for i in kgt_wins] + [(i, "disagree") for i in others]
    for i, why in [(i, why) for i, why in ordered if i not in chosen][:SELECT_DISAGREE]:
        chosen[i] = why
    indices = sorted(chosen)
    wins = [i for i in indices if any(o[i] for o in by_group.values())]
    losses = [i for i in indices if any(not o[i] for o in by_group.values())]
    return {"cell": cell, "indices": indices, "reason": {str(i): chosen[i] for i in indices},
            "has_success": bool(wins), "has_failure": bool(losses)}


def summary(rows: Rows, cells: Sequence[str] = (SEEN_CELL, MAIN_CELL, "D_seen")) -> dict[str, Any]:
    """Everything section 6 asks for, from the rows alone."""
    table = {g: {c: rate(rows, g, c) for c in cells} for g in GROUPS}
    comparisons = {c: {f"{a}-{b}": paired_difference(rows, a, b, c)
                       for a, b in (("K-GT", "C0"), ("K-GT", "I-GT"), ("I-GT", "C0"), ("K-Pred", "C0"), ("K-Pred", "K-GT"))}
                   for c in cells}
    return {"rates": table, "paired": comparisons, "pass_lines": pass_lines(rows),
            "errors": {g: {c: errors(rows, g, c) for c in cells} for g in GROUPS},
            "attribution": {g: {c: attribution(rows, g, c) for c in cells} for g in GROUPS},
            "k_pred_pick": {c: pick_table(rows, c) for c in cells},
            "selection": {c: select_episodes(rows, c) for c in cells},
            "bootstrap": {"resamples": BOOTSTRAPS, "seed": BOOTSTRAP_SEED}}
