"""Scoring of a method on the S5 offline benchmark (AFFO-71, S5-2; numpy only, reads records, no simulator).

A prediction file is `{"record": <interaction_record/v1 dict or null>, "status": one of s5_bench.STATUSES}`; the truth
file is `truth/<name>.json` (`s5_bench.write_truth`). Frames and units: robot base frame, metres, unit vectors; every
number reported in cm and degrees.

Per frame: the contact error (cm) between the selected grasp's point and the truth's; the class (`hit` within 3 cm,
`offset` 3-10 cm, `wrong` farther than 10 cm: the three classes of S3-2's table), the closing-line angle and the
approach angle to the truth. A frame without a record (the handle is not visible, nothing found) is a `wrong` frame
with `status` saying why; its error and angles are NaN (left out of the medians, counted in `n_no_record`).
Paired difference between two methods: the mean over frames of a - b, with a bootstrap 95 % interval over frames
(resampling frames, `BOOT` draws, fixed seed): the interval of the difference, not of each method.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from affordance_vla.affordance.record import Record, line_angle_deg, unit

HIT_M, WRONG_M = 0.03, 0.10  # S3-2's three classes: <= 3 cm hit, 3-10 cm offset, > 10 cm wrong target
BOOT, BOOT_SEED, BOOT_CI = 10000, 20261210, 95.0
CLASSES = ("hit", "offset", "wrong")


def classify(error_m: float) -> str:
    if not np.isfinite(error_m) or error_m > WRONG_M:
        return "wrong"
    return "hit" if error_m <= HIT_M else "offset"


def _grasp(record: dict | None):
    if record is None:
        return None
    r = Record.from_dict(record)
    return r.grasp(r.selected) if r.selected else None


def score_frame(pred: dict, truth: dict) -> dict:
    """One row: name-free numbers for one frame (see the module doc)."""
    g, t = _grasp(pred.get("record")), _grasp(truth["truth_record"])
    row = {
        "status": pred.get("status", "ok" if g else "no_record"),
        "error_cm": np.nan,
        "closing_deg": np.nan,
        "approach_deg": np.nan,
    }
    if g is not None and row["status"] == "ok":
        row["error_cm"] = 100.0 * float(np.linalg.norm(np.asarray(g.point) - np.asarray(t.point)))
        row["closing_deg"] = line_angle_deg(g.closing, t.closing)
        row["approach_deg"] = float(np.degrees(np.arccos(np.clip(unit(g.approach) @ unit(t.approach), -1, 1))))
    elif row["status"] == "ok":
        row["status"] = "no_record"
    row["cls"] = classify(row["error_cm"] / 100.0)
    row["hit"], row["wrong"] = float(row["cls"] == "hit"), float(row["cls"] == "wrong")
    return row


def load_rows(method_dir: Path | str, truth_dir: Path | str, names: list[str]) -> list[dict]:
    """Scored rows of `names` (frame names, in order). A frame without a prediction file is an error: a method must
    answer every frame (with `record: null` and a status if it found nothing)."""
    rows = []
    for name in names:
        pred = json.loads((Path(method_dir) / f"{name}.json").read_text())
        truth = json.loads((Path(truth_dir) / f"{name}.json").read_text())
        rows.append({"name": name, **score_frame(pred, truth)})
    return rows


def summarize(rows: list[dict]) -> dict:
    """Counts and rates of one method on one set of frames."""
    n = len(rows)
    err = np.array([r["error_cm"] for r in rows])
    ok = np.isfinite(err)

    def med(key):
        v = np.array([r[key] for r in rows])
        return float(np.median(v[np.isfinite(v)])) if np.isfinite(v).any() else None

    counts = {c: sum(r["cls"] == c for r in rows) for c in CLASSES}
    return {
        "n": n,
        "counts": counts,
        "hit3_rate": counts["hit"] / n if n else None,
        "wrong_rate": counts["wrong"] / n if n else None,
        "n_no_record": int((~ok).sum()),
        "statuses": {s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})},
        "error_cm_median": float(np.median(err[ok])) if ok.any() else None,
        "closing_deg_median": med("closing_deg"),
        "approach_deg_median": med("approach_deg"),
    }


def bootstrap_mean_diff(a: np.ndarray, b: np.ndarray) -> dict:
    """Mean of a - b over frames and its bootstrap interval (frames resampled with replacement)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(BOOT_SEED)
    means = d[rng.integers(0, len(d), size=(BOOT, len(d)))].mean(axis=1)
    lo, hi = np.percentile(means, [(100 - BOOT_CI) / 2, 100 - (100 - BOOT_CI) / 2])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi), "n": len(d), "boot": BOOT, "seed": BOOT_SEED}


def paired(rows_a: list[dict], rows_b: list[dict]) -> dict:
    """a minus b on the same frames: hit rate and wrong-target rate (in points), and the error in cm over the frames
    both answered."""
    if [r["name"] for r in rows_a] != [r["name"] for r in rows_b]:
        raise ValueError("the two methods must be scored on the same frames in the same order")
    out = {k: bootstrap_mean_diff([r[k] for r in rows_a], [r[k] for r in rows_b]) for k in ("hit", "wrong")}
    both = [(x, y) for x, y in zip(rows_a, rows_b) if np.isfinite(x["error_cm"]) and np.isfinite(y["error_cm"])]
    out["error_cm"] = (
        bootstrap_mean_diff([x["error_cm"] for x, _ in both], [y["error_cm"] for _, y in both]) if both else None
    )
    return out


def pass_line(summary: dict, line: dict) -> dict:
    """The registered line (`hit3_min`, `wrong_max`) against a summary."""
    hit_ok = summary["hit3_rate"] >= line["hit3_min"]
    wrong_ok = summary["wrong_rate"] <= line["wrong_max"]
    return {"hit3_ok": bool(hit_ok), "wrong_ok": bool(wrong_ok), "passed": bool(hit_ok and wrong_ok), **line}
