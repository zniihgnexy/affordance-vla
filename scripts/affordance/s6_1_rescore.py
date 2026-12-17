"""S6-1 step 4 (numpy only): the offline scores of the S5 methods against the old truth and the v2 truth, frame by frame.

Methods (their prediction files are read, never changed): the 2D head K-Pred of S5-1 / S5-4 (its plan files are turned into the
benchmark's prediction format under `<run>/preds/head2d/`, same frame hash checked), route A (AFFO-72's three variants), route B
(AFFO-71's `b_geo` and `b_oracle`), and the S3-2 head and the truth round trip as references. The scoring code is AFFO-71's
(`s5_score.py`) and the registered line is `configs/affordance/s5_score.yaml`: nothing about the classes or the line changes,
only the truth file each frame is scored against.

  python scripts/affordance/s6_1_rescore.py --run $W/runs/rc365_category/s6_1_v1 --bench $W/runs/rc365_category/s5_bench_v1
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

from affordance_vla.affordance import s5_score as sc
from affordance_vla.config import load_config

REPO = Path(__file__).resolve().parents[2]
CELLS = ("M_seen", "M_tall_thin")


def convert_kpred(plans: Path, truth_dir: Path, out: Path) -> dict:
    """K-Pred plan files (`<cell>_<seed>.json`) -> `<cell>_<index>.json` = {"record", "status"}; the pixel hash must equal the truth's."""
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted(plans.glob("*.json")):
        plan = json.loads(p.read_text())
        cell = p.stem.rsplit("_", 1)[0]
        name = f"{cell}_{plan['index']:03d}"
        truth = json.loads((truth_dir / f"{name}.json").read_text())
        if truth["frame_sha"] != plan["frame_sha"] or truth["seed"] != plan["seed"]:
            raise ValueError(f"{p.name}: the plan is not for the benchmark frame {name}")
        record = plan["record"]
        (out / f"{name}.json").write_text(json.dumps({"record": record, "status": "ok" if record else "no_record"}))
        n += 1
    return {"converted": n, "from": str(plans)}


def transitions(old: list[dict], new: list[dict]) -> dict:
    """How many frames moved between classes when only the truth changed."""
    return {f"{a}->{b}": c for (a, b), c in sorted(Counter((o["cls"], n["cls"]) for o, n in zip(old, new)).items())}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--bench", required=True)
    args = ap.parse_args()
    run, bench = Path(args.run), Path(args.bench)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    cat_dir = work / "runs/rc365_category"
    reg = load_config(REPO / "configs/affordance/s5_score.yaml")
    old_truth, new_truth = bench / "truth", run / "benchmark_truth_v2/truth"
    methods = {
        "head2d": run / "preds/head2d",
        "pointmap_main": cat_dir / "s5_3_point_v1/preds/pointmap_main",
        "pointmap_no_vlm": cat_dir / "s5_3_point_v1/preds/pointmap_no_vlm",
        "pointmap_frames_654": cat_dir / "s5_3_point_v1/preds/pointmap_frames_654",
        "b_geo": cat_dir / "s5_2_reg_v1/preds/b_geo",
        "b_oracle": cat_dir / "s5_2_reg_v1/preds/b_oracle",
        "s32": cat_dir / "s5_2_reg_v1/preds/s32",
        "roundtrip": cat_dir / "s5_2_reg_v1/preds/roundtrip",
    }
    conv = convert_kpred(cat_dir / "s5_1_v1/kpred/plans", old_truth, methods["head2d"])
    manifest = json.loads((bench / "manifest.json").read_text())
    problem = {k for k, r in json.loads((run / "new_truth_report.json").read_text())["frames"].items() if r["status"] == "problem"}
    result: dict = {"registered": "configs/affordance/s5_score.yaml", "head2d_conversion": conv, "cells": {}}
    for cell in CELLS:
        names = [f["name"] for f in manifest["frames"] if f["cell"] == cell]
        entry: dict = {"n": len(names), "problem_frames": sorted(n for n in names if n in problem), "methods": {}}
        rows_new = {}
        for m, d in methods.items():
            old = sc.load_rows(d, old_truth, names)
            new = sc.load_rows(d, new_truth, names)
            rows_new[m] = new
            row = {"old": sc.summarize(old), "new": sc.summarize(new), "transitions": transitions(old, new),
                   "changed_frames": {o["name"]: {"error_cm": [o["error_cm"], n["error_cm"]], "cls": [o["cls"], n["cls"]]}
                                      for o, n in zip(old, new) if o["name"] in problem}}
            if cell == reg["pass_line"]["cell"]:
                row["pass_line_old"], row["pass_line_new"] = sc.pass_line(row["old"], reg["pass_line"]), sc.pass_line(row["new"], reg["pass_line"])
            entry["methods"][m] = row
        entry["paired_new"] = {f"{a}-{b}": sc.paired(rows_new[a], rows_new[b]) for a, b in
                               (("b_geo", "head2d"), ("pointmap_main", "head2d"), ("b_geo", "pointmap_main"))}
        result["cells"][cell] = entry
        for m, r in entry["methods"].items():
            o, n = r["old"], r["new"]
            print(f"{cell:12s} {m:20s} old {o['counts']['hit']:2d}/{o['counts']['offset']:2d}/{o['counts']['wrong']:2d}  "
                  f"new {n['counts']['hit']:2d}/{n['counts']['offset']:2d}/{n['counts']['wrong']:2d}  "
                  f"hit3 {o['hit3_rate']:.3f}->{n['hit3_rate']:.3f} wrong {o['wrong_rate']:.3f}->{n['wrong_rate']:.3f}")
    (run / "rescore.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
