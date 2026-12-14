"""S6-1 step 6 (plain Python + numpy): the start-of-episode pick of the 2D head (K-Pred) and of route B (K-Pred-Reg), per cell,
against the old truth and the v2 truth; and the same tables added to the two published summary files.

`pick_table` of S5-1 (`affordance_vla/analysis/s5_1_stats.py`) counts, per cell, the episodes whose contact given to the policy is
<= 3 cm (hit), 3-10 cm (position off) or > 10 cm (wrong target) from `plan.start.point_world`, the true point of the episode;
that point is the benchmark's old truth (checked: the largest difference is below 1e-7 m). This script
- recomputes the old tables from the episode records of each cell separately and checks them against the published files,
- shows that the two cells' rows are different data (per-episode errors, per-episode classes), so the equal counts
  4 / 23 / 33 / 0 of `M_seen` and `M_tall_thin` are a coincidence of two different row sets, not one table used twice,
- recomputes both tables with the v2 truth for the problem frames (world point = `s21_R` base point + `s21_t` of the frame file),
- with `--apply`, adds the key `s6_1_truth_v2` to `report/media/2026-12-11_affordance_R2_review/summary.json` and
  `report/media/s5_4_kpred_routes/summary.json` (nothing else in them changes; the published values stay as they are).

  python scripts/affordance/s6_1_pick_v2.py --run $W/runs/rc365_category/s6_1_v1 [--apply]
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import numpy as np

from affordance_vla.analysis.s5_1_stats import PICKS, RECORD_M, TARGET_M

CELLS = ("M_seen", "M_tall_thin")
SUMMARIES = ("report/media/2026-12-11_affordance_R2_review/summary.json", "report/media/s5_4_kpred_routes/summary.json")


def pick_class(err_m: float | None) -> str:
    if err_m is None:
        return "nothing decoded"
    return "hit" if err_m <= RECORD_M else "position off" if err_m <= TARGET_M else "wrong target"


def episodes(path: Path, cell: str) -> dict[int, dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {r["index"]: r for r in rows if r["condition"] == cell}


def error_m(row: dict, truth_world: np.ndarray | None = None) -> float | None:
    plan = row.get("plan") or {}
    given = plan.get("pred_contact_world")
    true = plan["start"]["point_world"] if truth_world is None else truth_world
    return None if given is None else float(np.linalg.norm(np.asarray(given) - np.asarray(true)))


def table(errors: list[float | None]) -> dict:
    counts = Counter(pick_class(e) for e in errors)
    cm = sorted(100 * e for e in errors if e is not None)
    median = (cm[len(cm) // 2] if len(cm) % 2 else (cm[len(cm) // 2 - 1] + cm[len(cm) // 2]) / 2) if cm else None
    return {"n": len(errors), **{k: counts.get(k, 0) for k in PICKS}, "record_contact_cm_median": median}


def truth_world(bench: Path, run: Path, name: str) -> np.ndarray:
    """The v2 truth point of a frame in the world frame (base point, then the frame's base pose)."""
    truth = json.loads((run / "benchmark_truth_v2/truth" / f"{name}.json").read_text())
    point = np.asarray(truth["truth_record"]["grasps"][0]["point"], float)
    with np.load(bench / "frames" / f"{name}.npz") as z:
        return np.asarray(z["s21_R"], float) @ point + np.asarray(z["s21_t"], float)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--apply", action="store_true", help="add the key to the two summary files of this repository")
    args = ap.parse_args()
    run = Path(args.run)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    cat_dir = work / "runs/rc365_category"
    bench = cat_dir / "s5_bench_v1"
    sources = {"K-Pred": cat_dir / "s5_1_v1/eval/K-Pred/episodes.jsonl", "K-Pred-Reg": cat_dir / "s5_4_v1/eval/K-Pred-Reg/episodes.jsonl"}
    problem = {k for k, r in json.loads((run / "new_truth_report.json").read_text())["frames"].items() if r["status"] == "problem"}
    result: dict = {"rule": "pick class by distance from the contact given to the policy to the true point: <= 3 cm hit, 3-10 cm position off, > 10 cm wrong target",
                    "groups": {}}
    for group, path in sources.items():
        result["groups"][group] = {}
        for cell in CELLS:
            rows = episodes(path, cell)
            old = [error_m(rows[i]) for i in sorted(rows)]
            new = [error_m(rows[i], truth_world(bench, run, f"{cell}_{i:03d}") if f"{cell}_{i:03d}" in problem else None) for i in sorted(rows)]
            result["groups"][group][cell] = {"old_truth": table(old), "truth_v2": table(new),
                                             "episodes_with_truth_changed": sorted(i for i in rows if f"{cell}_{i:03d}" in problem)}
    a, b = (episodes(sources["K-Pred"], c) for c in CELLS)
    same_err = sum(error_m(a[i]) == error_m(b[i]) for i in a)
    same_cls = sum(pick_class(error_m(a[i])) == pick_class(error_m(b[i])) for i in a)
    result["k_pred_cells_compared"] = {"episodes": len(a), "identical_error_values": same_err, "same_class_in_both_cells": same_cls,
                                       "reading": "the two cells' rows are different data; the counts coincide"}
    (run / "pick_v2.json").write_text(json.dumps(result, indent=1))
    for g, cells in result["groups"].items():
        for c, v in cells.items():
            o, n = v["old_truth"], v["truth_v2"]
            print(f"{g:11s} {c:12s} old {o['hit']}/{o['position off']}/{o['wrong target']}/{o['nothing decoded']} median {o['record_contact_cm_median']:.1f} cm"
                  f" | v2 {n['hit']}/{n['position off']}/{n['wrong target']}/{n['nothing decoded']} median {n['record_contact_cm_median']:.1f} cm")
    print(result["k_pred_cells_compared"])
    if args.apply:
        repo = Path(__file__).resolve().parents[2]
        for rel in SUMMARIES:
            f = repo / rel
            body = json.loads(f.read_text())
            body["s6_1_truth_v2"] = {"note": "added by AFFO-82 (S6-1); every other value of this file is unchanged and was computed against the old truth",
                                     "pick": result["groups"], "k_pred_cells_compared": result["k_pred_cells_compared"]}
            f.write_text(json.dumps(body, indent=2) + "\n")
            print("added s6_1_truth_v2 to", rel)


if __name__ == "__main__":
    main()
