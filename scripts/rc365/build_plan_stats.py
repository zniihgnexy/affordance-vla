"""Build `plan_stats.json` from the pretrain records of AFFO-15 / AFFO-20 and the plan table (CPU; seconds).

  /data/xinyizheng/envs/starvla/bin/python scripts/rc365/build_plan_stats.py [--table plans_v2] \
      [--out plan_stats_v2.json]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from affordance_vla.plan.rc365_plan_events import MIN_LIFT_M, SLIDE
from affordance_vla.plan.rc365_plan_stats import (
    best_reference,
    category_offsets,
    object_offset,
    part_offset,
    task_directions,
)

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
SOURCES = ("runs/rc365_plan/extract_faucet_v2", "runs/rc365_labels/extract_v1", "runs/rc365_plan/extract_picks_v1")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--table", default="plans_v2")
    parser.add_argument("--out", default="plan_stats_v2.json")
    args = parser.parse_args()
    table, seen = W / "runs/rc365_plan" / args.table, set()
    per_task: dict[str, dict] = {}
    for source in SOURCES:
        for path in sorted((W / source / "episodes").glob("pretrain_*.json")):
            result = json.loads(path.read_text())
            key = (result["task"], result["episode"])
            plan_file = table / result["task"] / f"episode_{result['episode']:06d}.npz"
            if key in seen or not plan_file.exists():
                continue
            seen.add(key)
            event = next(e for e in result["events"] if e["kind"] == "part" or e.get("lift_m", 0) >= MIN_LIFT_M)
            row = per_task.setdefault(result["task"], {"kind": event["kind"], "events": [], "plans": []})
            row["events"].append(event)
            with np.load(plan_file) as data:
                row["plans"].append({k: data[k] for k in ("approach", "closing", "motion", "turn")})
    stats: dict = {"source": {"table": args.table, "tasks": {t: len(r["events"]) for t, r in per_task.items()}}}
    for task, row in per_task.items():
        plans = {k: np.stack([p[k] for p in row["plans"]]) for k in ("approach", "closing", "motion", "turn")}
        entry = {"n": len(row["events"]), "kind": row["kind"], **task_directions(**plans)}
        if row["kind"] == "part":
            joined = [e for e in row["events"] if e.get("joint_type") is not None]
            signs = [np.sign(e["q_end"] - e["q_start"]) for e in joined if abs(e["q_end"] - e["q_start"]) > 1e-3]
            ref = best_reference(joined)
            offsets = np.array([part_offset(e, ref) for e in joined])
            majority = float(np.sign(np.sum(signs))) or 1.0
            entry |= {"reference": ref, "offset": offsets.mean(axis=0).tolist(),
                      "offset_std": offsets.std(axis=0).tolist(),
                      "joint": "slide" if joined[0]["joint_type"] == SLIDE else "hinge", "sign": majority,
                      "sign_share": float(np.mean(np.array(signs) == majority))}
        else:
            entry["categories"] = category_offsets([(e["category"], object_offset(e)) for e in row["events"]])
        stats[task] = entry
    out = W / "runs/rc365_plan" / args.out
    out.write_text(json.dumps(stats, indent=1))
    for task, entry in stats.items():
        if task != "source":
            shown = {k: v for k, v in entry.items() if k != "categories"}
            print(task, shown, len(entry.get("categories", {})), "categories")


if __name__ == "__main__":
    main()
