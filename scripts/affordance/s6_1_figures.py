"""S6-1 step 7: the figures of the truth audit (reads the files of the S6-1 run; writes PNGs under report/media/s6_1_truth_audit/).

One frame explained in full (the first `M_tall_thin` problem frame, in index order, whose route-B reading is an offset under the
old truth and a hit under the v2 truth), the distribution over the 120 frames, the offline classes of every method under both
truths, and the 15 changed frames as an appendix.

  python scripts/affordance/s6_1_figures.py --run $W/runs/rc365_category/s6_1_v1 [--out report/media/s6_1_truth_audit]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from affordance_vla.affordance import category as cat
from affordance_vla.affordance.s6_audit import load, mug_fit
from affordance_vla.config import load_config
from affordance_vla.viz import s6_figs as figs

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="report/media/s6_1_truth_audit")
    args = ap.parse_args()
    run, out = Path(args.run), REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    cat_dir = work / "runs/rc365_category"
    audit = json.loads((run / "audit/audit_old_truth.json").read_text())
    report = json.loads((run / "new_truth_report.json").read_text())
    rescore = json.loads((run / "rescore.json").read_text())
    problem = sorted(k for k, r in report["frames"].items() if r["status"] == "problem")
    figs.distribution(audit, out / "01_distribution.png", report["flag_cm"], report["accept_cm"])
    figs.scores(rescore, out / "03_scores_old_vs_v2.png")
    changed = rescore["cells"]["M_tall_thin"]["methods"]["b_geo"]["changed_frames"]
    pick = next(k for k in problem if k.startswith("M_tall_thin") and changed[k]["cls"] == ["offset", "hit"])
    cfg = load_config(REPO / "configs/affordance/s5_bench.yaml")
    model = cat.load_model(work / cfg["models"]["mug_handle"])
    tree = cKDTree(model.field.points)
    g = load(run / "geom" / f"{pick}.npz")
    fit = mug_fit(g)
    preds = {"route B (B-geo)": cat_dir / "s5_2_reg_v1/preds/b_geo", "2D head": run / "preds/head2d"}
    pts = figs.load_pred_points(preds, pick)
    old_point = np.asarray(g["gt_contact_base_frame_file"], float)
    new_point = np.asarray(json.loads((run / "benchmark_truth_v2/truth" / f"{pick}.json").read_text())["truth_record"]["grasps"][0]["point"], float)
    marks = {"old truth": (old_point, figs.OLD, "*", 17), "v2 truth": (new_point, figs.NEW, "D", 9)}
    for label, colour, mk in (("route B (B-geo)", figs.ROUTE_B, "o"), ("2D head", figs.HEAD2D, "s")):
        if pts[label] is not None:
            marks[label] = (pts[label], colour, mk, 9)
    figs.example(g, fit, model, tree, marks, report["frames"][pick]["old"], {**report["frames"][pick]["new"], **{k: report["frames"][pick][k] for k in ("moved_cm", "closing_change_deg", "approach_change_deg")}},
                 out / "02_one_frame.png", pick)
    grid = []
    for k in problem:
        gk = load(run / "geom" / f"{k}.npz")
        newk = np.asarray(json.loads((run / "benchmark_truth_v2/truth" / f"{k}.json").read_text())["truth_record"]["grasps"][0]["point"], float)
        grid.append((k, gk, mug_fit(gk), np.asarray(gk["gt_contact_base_frame_file"], float), newk))
    figs.appendix_grid(grid, out / "04_appendix_changed_frames.png")
    print("example frame:", pick, "->", out)


if __name__ == "__main__":
    main()
