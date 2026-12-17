"""Where did a closed-loop episode with a learned map's plan go wrong? (AFFO-60, S3-2; numpy only.)

Every episode of the predicted-plan run falls into exactly one class, by this tree (thresholds in metres):

1. `map_wrong`: the map found nothing, or the contact it chose (the record's selected grasp) is more than 3 cm from the
   true contact (the oracle's, the one the true-plan run is given). Sub-classes: `nothing decoded`; `wrong target` (more
   than 10 cm away: the S2-1 association radius, a different place); `position off` (3 to 10 cm: right place, bad
   contact).
2. `not_followed`: the map is right but the first interaction event (first finger contact with a part / first close
   command) is not within 3 cm of the predicted contact, or there was no event.
3. `followed_failed`: the first event is within 3 cm of the predicted contact and the episode did not succeed.
4. `success`: map right, followed, succeeded.

`success_by_class` reports the success rate inside each class too (a wrong map can still succeed). `auroc` says
whether a score separates `map_wrong` from the rest (the confidence of the chosen candidate; low confidence
should mean wrong).
"""

from __future__ import annotations

import numpy as np

MAP_M = 0.03
TARGET_M = 0.10
FOLLOW_M = 0.03
CLASSES = ("map_wrong", "not_followed", "followed_failed", "success")
SUBCLASSES = ("nothing decoded", "wrong target", "position off")


def map_error_m(plan: dict) -> float | None:
    """Distance of the chosen contact to the true one, None if nothing was decoded."""
    return plan.get("pred_to_true_m")


def classify(row: dict) -> tuple[str, str | None]:
    """(class, sub-class or None) of one episode record of the predicted-plan run."""
    plan = row["plan"]
    err = map_error_m(plan)
    if err is None:
        return "map_wrong", "nothing decoded"
    if err > MAP_M:
        return "map_wrong", "wrong target" if err > TARGET_M else "position off"
    d = plan.get("first_event_to_pred_m")
    if d is None or d > FOLLOW_M:
        return "not_followed", None
    return ("success", None) if row["success"] else ("followed_failed", None)


def chosen_confidence(plan: dict) -> float:
    """The chosen candidate's confidence (0 if nothing was decoded)."""
    rec = plan.get("record")
    if not rec or not rec.get("part"):
        return 0.0
    k = plan.get("chosen")
    log = rec.get("decode_log") or []
    return float(log[k]["confidence"]) if k is not None and k < len(log) else float(rec["part"].get("confidence", 0.0))


def auroc(score: np.ndarray, positive: np.ndarray) -> float | None:
    """P(score of a random positive > score of a random negative), ties half; None if a side is empty."""
    score, positive = np.asarray(score, float), np.asarray(positive, bool)
    pos, neg = score[positive], score[~positive]
    if not len(pos) or not len(neg):
        return None
    wins = (pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum()
    return float(wins / (len(pos) * len(neg)))


def bootstrap(fn, n: int, reps: int = 4000, seed: int = 0) -> tuple[float, float]:
    """95% interval of `fn(indices)` over resamples of n episodes (None results are skipped)."""
    rng = np.random.default_rng(seed)
    vals = [v for v in (fn(rng.integers(0, n, n)) for _ in range(reps)) if v is not None]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def attribution(rows: list[dict]) -> dict:
    """Counts of the four classes (and sub-classes), overall and per task, success inside each class, and the AUROC of
    the chosen candidate's confidence for `map_wrong` with its interval."""
    labelled = [(r, *classify(r)) for r in rows]

    def count(sel) -> dict:
        part = [(c, s, r) for r, c, s in labelled if sel(r)]
        out = {"n": len(part), **{c: sum(1 for k, _, _ in part if k == c) for c in CLASSES}}
        out["map_wrong_by"] = {s: sum(1 for k, x, _ in part if k == "map_wrong" and x == s) for s in SUBCLASSES}
        out["success_by_class"] = {c: sum(1 for k, _, r in part if k == c and r["success"]) for c in CLASSES}
        return out

    tasks = sorted({r["task"] for r in rows})
    wrong = np.array([c == "map_wrong" for _, c, _ in labelled])
    conf = np.array([chosen_confidence(r["plan"]) for r in rows])
    point = auroc(-conf, wrong)
    low, high = bootstrap(lambda i: auroc(-conf[i], wrong[i]), len(rows)) if point is not None else (None, None)
    return {
        "all": count(lambda r: True),
        "by_task": {t: count(lambda r, t=t: r["task"] == t) for t in tasks},
        "auroc_confidence_for_map_wrong": {
            "value": point,
            "low": low,
            "high": high,
            "n_wrong": int(wrong.sum()),
            "n": len(rows),
        },
    }


def paired(new: list[dict], ref: list[dict], key=("task", "index")) -> dict:
    """The episodes of `new` (predicted plan) and `ref` (the true plan, same seeds) matched by key: success of each, the
    paired difference with a 95% interval (episodes resampled), and the first event within 3 / 5 cm of the true contact
    (both runs) and of the predicted contact (new)."""
    ref_by = {tuple(r[k] for k in key): r for r in ref}
    pairs = [(r, ref_by[tuple(r[k] for k in key)]) for r in new if tuple(r[k] for k in key) in ref_by]
    n = len(pairs)
    a = np.array([p[0]["success"] for p in pairs], float)
    b = np.array([p[1]["success"] for p in pairs], float)
    low, high = bootstrap(lambda i: float((a[i] - b[i]).mean()), n)

    def within(rows: list[dict], field: str, r: float) -> int:
        return sum(1 for x in rows if x["plan"].get(field) is not None and x["plan"][field] <= r)

    new_rows, ref_rows = [p[0] for p in pairs], [p[1] for p in pairs]
    return {
        "n": n,
        "seeds_equal": all(p[0]["seed"] == p[1]["seed"] for p in pairs),
        "success_new": int(a.sum()),
        "success_ref": int(b.sum()),
        "success_diff": {"value": float((a - b).mean()), "low": low, "high": high},
        "both_success": int((a * b).sum()),
        "only_new": int((a * (1 - b)).sum()),
        "only_ref": int(((1 - a) * b).sum()),
        "first_event_to_true": {
            f"{c}cm": {
                "new": within(new_rows, "distance_to_true", c / 100),
                "ref": within(ref_rows, "distance_to_true", c / 100),
            }
            for c in (3, 5)
        },
        "first_event_to_pred": {
            f"{c}cm": {
                "new": within(new_rows, "first_event_to_pred_m", c / 100),
                "ref (its given contact = the true one)": within(ref_rows, "distance_to_true", c / 100),
            }
            for c in (3, 5)
        },
    }
