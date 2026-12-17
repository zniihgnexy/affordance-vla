"""S6-1 step 5 (numpy only): which earlier results used a contact point that is not on the handle. Only counts, nothing is changed.

1. S5-1's K-GT closed-loop plans (`eval/K-GT/episodes.jsonl`, cells `M_seen` and `M_tall_thin`, 60 episodes each): the contact
   the policy was given (`plan.start.point_world`) against the benchmark's old truth of the same episode (same seed, same frame
   hash), and whether that frame is a problem frame of the S6-1 audit; K-GT and C0 success on those episodes, paired by index.
2. S4-1's training labels (`labels/CoffeeSetupMug/episode_*/category_event.npz`, 102 demonstrations): the label point and the
   demonstrated contact in the instance's body frame against the handle of that instance (`s6_handle` on the extraction run's
   3000-point surface). The label of a demonstration is the category version of THAT grasp (`near` snapping), so a label on
   the body mostly means the human grasped the body.

  python scripts/affordance/s6_1_affected.py --run $W/runs/rc365_category/s6_1_v1
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from affordance_vla.affordance.s6_handle import fit_mug, point_metrics
from affordance_vla.config import load_config
from affordance_vla.plan.category_frame import fit_frame
from affordance_vla.plan.rc365_events import load_surface, mean_up

REPO = Path(__file__).resolve().parents[2]
CELLS = ("M_seen", "M_tall_thin")
MIN_LIFT_M = 0.03  # the same rule as `rc365_category_data.mug_sources`


def kgt_plans(cat_dir: Path, run: Path, flag_cm: float) -> dict:
    report = json.loads((run / "new_truth_report.json").read_text())["frames"]
    rows = {g: {} for g in ("K-GT", "C0")}
    for g in rows:
        for line in (cat_dir / "s5_1_v1/eval" / g / "episodes.jsonl").read_text().splitlines():
            r = json.loads(line) if line.strip() else None
            if r and r["condition"] in CELLS:
                rows[g][f"{r['condition']}_{r['index']:03d}"] = r
    out = {"flag_cm": flag_cm, "cells": {}}
    worst = 0.0
    for cell in CELLS:
        names = sorted(n for n in rows["K-GT"] if n.startswith(cell + "_"))
        problem = [n for n in names if report[n]["status"] == "problem"]
        for n in names:
            with np.load(cat_dir / "s5_bench_v1/frames" / f"{n}.npz") as z:
                if int(z["seed"]) != rows["K-GT"][n]["seed"]:
                    raise ValueError(f"{n}: the K-GT episode is not the benchmark frame")
                worst = max(worst, float(np.linalg.norm(np.array(rows["K-GT"][n]["plan"]["start"]["point_world"]) - z["gt_contact_world"])))
        wins = lambda g, ns: [int(bool(rows[g][n]["success"])) for n in ns]  # noqa: E731
        rest = [n for n in names if n not in problem]
        out["cells"][cell] = {
            "episodes": len(names), "contact_on_body": len(problem), "problem_frames": problem,
            "k_gt_success_on_problem": [sum(wins("K-GT", problem)), len(problem)],
            "c0_success_on_problem": [sum(wins("C0", problem)), len(problem)],
            "k_gt_success_on_rest": [sum(wins("K-GT", rest)), len(rest)],
            "c0_success_on_rest": [sum(wins("C0", rest)), len(rest)],
        }
    out["max_plan_point_vs_old_truth_m"] = worst
    return out


def instances(extract: Path) -> dict[str, dict]:
    """Per mug instance: surface, up and the fit; per episode: the instance of its first lifted grasp."""
    found, per_episode = {}, {}
    for p in sorted((extract / "episodes").glob("pretrain_CoffeeSetupMug_*.json")):
        r = json.loads(p.read_text())
        for e in r["events"]:
            if e["kind"] == "object" and e["category"] == "mug" and e["lift_m"] >= MIN_LIFT_M:
                found.setdefault(e["instance"], []).append(np.asarray(e["rest_rot"], float).reshape(3, 3).T @ np.array([0, 0, 1.0]))
                per_episode[r["episode"]] = e["instance"]
                break
    fits = {}
    for name, ups in found.items():
        up, _ = mean_up(ups)
        surface = load_surface(extract, name)
        frame = fit_frame(surface.points, up)
        fits[name] = (surface.points, fit_mug(surface.points, up, frame.rotation[0]))
    return {"fits": fits, "per_episode": per_episode}


def training_labels(cat_dir: Path, extract: Path, flag_cm: float) -> dict:
    inst = instances(extract)
    rows = []
    for d in sorted((cat_dir / "s4_1_v1/labels/CoffeeSetupMug").glob("episode_*")):
        ep = int(d.name.split("_")[1])
        if ep not in inst["per_episode"]:
            continue
        pts, fit = inst["fits"][inst["per_episode"][ep]]
        with np.load(d / "category_event.npz", allow_pickle=True) as z:
            label, demo = np.asarray(z["body_point"], float), np.asarray(z["demo_contact_body"], float)
        rows.append({"episode": ep, "instance": inst["per_episode"][ep],
                     "label_to_handle_cm": point_metrics(fit, pts, label)["to_handle_cm"],
                     "demo_to_handle_cm": point_metrics(fit, pts, demo)["to_handle_cm"]})
    lab = np.array([r["label_to_handle_cm"] for r in rows])
    demo = np.array([r["demo_to_handle_cm"] for r in rows])
    return {"flag_cm": flag_cm, "demos": len(rows), "label_off_handle": int((lab > flag_cm).sum()),
            "demonstrated_contact_off_handle": int((demo > flag_cm).sum()),
            "label_off_and_demo_off": int(((lab > flag_cm) & (demo > flag_cm)).sum()),
            "label_off_but_demo_on": int(((lab > flag_cm) & (demo <= flag_cm)).sum()),
            "label_on_but_demo_off": int(((lab <= flag_cm) & (demo > flag_cm)).sum()),
            "instances": len({r["instance"] for r in rows}), "rows": rows,
            "note": "3000-point surface of the extraction run: distances are to the nearest handle sample (a few mm resolution)"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--flag-cm", type=float, default=1.0)
    args = ap.parse_args()
    run = Path(args.run)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    cfg = load_config(REPO / "configs/affordance/s4_1_category.yaml")
    cat_dir = work / "runs/rc365_category"
    result = {"s5_1_k_gt": kgt_plans(cat_dir, run, args.flag_cm),
              "s4_1_training_labels": training_labels(cat_dir, work / cfg["extract"], args.flag_cm)}
    (run / "affected.json").write_text(json.dumps(result, indent=1))
    k, t = result["s5_1_k_gt"], result["s4_1_training_labels"]
    for c, v in k["cells"].items():
        print(c, "K-GT plan contact on the body:", v["contact_on_body"], "of", v["episodes"], "| K-GT wins there", v["k_gt_success_on_problem"], "C0", v["c0_success_on_problem"])
    print("max |K-GT plan point - old truth| m:", k["max_plan_point_vs_old_truth_m"])
    print("S4-1 labels off the handle:", t["label_off_handle"], "of", t["demos"], "| demonstrated contact off:", t["demonstrated_contact_off_handle"],
          "| label off, demo on:", t["label_off_but_demo_on"], "| instances", t["instances"])


if __name__ == "__main__":
    main()
