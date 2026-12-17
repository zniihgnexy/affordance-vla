"""S5-3 acceptance 5: the numbers of the delivery recomputed from the record files with plain Python.

Reads `preds/<method>/<frame>.json` and `truth/<frame>.json` only (json + math); per frame the contact error between the
selected grasp's point and the truth's, the class (<= 3 cm hit, 3-10 cm offset, > 10 cm wrong, no record = wrong), the
rates per cell and the paired difference to the reference with a bootstrap interval. The only numpy used is the random
generator of the registered bootstrap (seed 20261210, 10 000 draws of frames, 95 %), so the draws are the registered
ones. Compares everything with `scores.json` of `s5_bench_score.py` and exits 1 when a number differs by more than 1e-9.
Writes `<out>/recompute.json`, `<out>/failure_types.json` (where a miss comes from) and a markdown table.

  python scripts/affordance/s5_3_recompute.py --root $W/runs/rc365_category/s5_bench_v1 \
      --scores $RUN/scores --out $RUN/scores --reference s32 --method s32=<dir> --method pointmap_main=<dir> ...
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

HIT_M, WRONG_M = 0.03, 0.10
BOOT, SEED, CI = 10000, 20261210, 95.0


def selected_point(pred: dict):
    rec = pred.get("record")
    if not rec or pred.get("status", "ok") != "ok" or not rec.get("selected"):
        return None
    return next(g["point"] for g in rec["grasps"] if g["id"] == rec["selected"])


def error_cm(pred: dict, truth: dict) -> float:
    p = selected_point(pred)
    if p is None:
        return math.nan
    t = truth["truth_record"]["grasps"][0]["point"]
    return 100.0 * math.dist(p, t)


def klass(err_cm: float) -> str:
    if math.isnan(err_cm) or err_cm / 100 > WRONG_M:
        return "wrong"
    return "hit" if err_cm / 100 <= HIT_M else "offset"


def boot(a: list[float], b: list[float]) -> dict:
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(SEED)
    means = d[rng.integers(0, len(d), size=(BOOT, len(d)))].mean(axis=1)
    lo, hi = np.percentile(means, [(100 - CI) / 2, 100 - (100 - CI) / 2])
    return {"diff": float(d.mean()), "lo": float(lo), "hi": float(hi)}


def failure_type(pred: dict, truth: dict) -> str:
    rec = pred.get("record")
    if not rec or selected_point(pred) is None:
        return "no record"
    t = truth["truth_record"]["grasps"][0]["point"]
    d = [100 * math.dist(g["point"], t) for g in rec["grasps"]]
    sel = next(i for i, g in enumerate(rec["grasps"]) if g["id"] == rec["selected"])
    if d[sel] <= 3:
        return "hit"
    if min(d) <= 3:
        return "proposed within 3 cm, another one selected"
    return "nearest candidate 3-10 cm" if min(d) <= 10 else "no candidate within 10 cm"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reference", default="s32")
    ap.add_argument("--method", action="append", required=True, metavar="NAME=DIR")
    args = ap.parse_args()
    root, methods = Path(args.root), dict(m.split("=", 1) for m in args.method)
    manifest = json.loads((root / "manifest.json").read_text())
    theirs = json.loads((Path(args.scores) / "scores.json").read_text())
    result: dict = {}
    types: dict = {}
    worst = 0.0
    for cell in theirs["cells"]:
        names = [f["name"] for f in manifest["frames"] if f["cell"] == cell]
        truths = {n: json.loads((root / "truth" / f"{n}.json").read_text()) for n in names}
        rows = {}
        for m, d in methods.items():
            preds = {n: json.loads((Path(d) / f"{n}.json").read_text()) for n in names}
            errs = [error_cm(preds[n], truths[n]) for n in names]
            rows[m] = {"err": errs, "cls": [klass(e) for e in errs]}
            types[f"{cell}/{m}"] = {}
            for n in names:
                k = failure_type(preds[n], truths[n])
                types[f"{cell}/{m}"][k] = types[f"{cell}/{m}"].get(k, 0) + 1
        result[cell] = {}
        for m, r in rows.items():
            n = len(names)
            mine = {
                "hit3_rate": r["cls"].count("hit") / n,
                "wrong_rate": r["cls"].count("wrong") / n,
                "offset": r["cls"].count("offset"),
                "n_no_record": sum(math.isnan(e) for e in r["err"]),
            }
            good = sorted(e for e in r["err"] if not math.isnan(e))
            mine["error_cm_median"] = (good[len(good) // 2] + good[(len(good) - 1) // 2]) / 2 if good else None
            ref = theirs["cells"][cell]["summary"][m]
            for key, want in (
                ("hit3_rate", ref["hit3_rate"]),
                ("wrong_rate", ref["wrong_rate"]),
                ("offset", ref["counts"]["offset"]),
                ("n_no_record", ref["n_no_record"]),
                ("error_cm_median", ref["error_cm_median"]),
            ):
                if want is not None:
                    worst = max(worst, abs(mine[key] - want))
            if m != args.reference:
                b = rows[args.reference]
                both = [(x, y) for x, y in zip(r["err"], b["err"]) if not math.isnan(x) and not math.isnan(y)]
                mine["paired_vs_" + args.reference] = {
                    "hit": boot([float(c == "hit") for c in r["cls"]], [float(c == "hit") for c in b["cls"]]),
                    "wrong": boot([float(c == "wrong") for c in r["cls"]], [float(c == "wrong") for c in b["cls"]]),
                    "error_cm": boot([x for x, _ in both], [y for _, y in both]) if both else None,
                }
                for k, v in mine["paired_vs_" + args.reference].items():
                    want = theirs["cells"][cell]["paired"][m][k]
                    if v and want:
                        worst = max(worst, *(abs(v[x] - want[x]) for x in ("diff", "lo", "hi")))
            result[cell][m] = mine
    out = Path(args.out)
    (out / "recompute.json").write_text(json.dumps(result, indent=1))
    (out / "failure_types.json").write_text(json.dumps(types, indent=1))
    print(f"largest difference to scores.json: {worst:.2e}")
    return 0 if worst <= 1e-9 else 1


if __name__ == "__main__":
    sys.exit(main())
