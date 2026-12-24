"""S7-1 (AFFO-89): redundancy and usefulness of the plan's direction. CPU only, reads existing files, writes only <out>.

  source envs/server/project_env.sh; export PYTHONPATH=$PWD
  python scripts/affordance/s7_1_run.py --config configs/rc365/s7_1/analysis.yaml --part redundancy
  python scripts/affordance/s7_1_run.py --config configs/rc365/s7_1/analysis.yaml --part usefulness
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from affordance_vla.analysis import s7_1_redundancy as red
from affordance_vla.analysis import s7_1_samples as smp
from affordance_vla.analysis import s7_1_stats as stats
from affordance_vla.config import load_config

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))


def redundancy(cfg: dict, out: Path) -> dict:
    s41, extract = W / cfg["s4_1"], W / cfg["extract"]
    excl = tuple(cfg["exclude"])
    samples, surfaces = [], {}
    for task in ("CoffeeSetupMug", "OpenDrawer"):
        di = smp.mug_instances(extract) if task == "CoffeeSetupMug" else smp.drawer_handles(s41, W)
        rows = smp.load_samples(s41, extract, task, di, cfg["bundle"], excl)
        for inst in {r.instance for r in rows}:
            surfaces[(task, inst)] = smp.surface_of(task, inst, extract, s41)
        samples += rows
    resid = red.residual_rows(samples, surfaces, cfg["geometry"])
    summary = red.residual_summary(resid)
    conflict = red.same_contact(samples, cfg["same_contact"]["radius_m"], cfg["same_contact"]["differ_deg"])
    result = {"samples": len(samples), "residual_summary": summary, "same_contact": conflict,
              "reading": {t: red.reading(summary[f"{t}/all"], conflict[t], cfg["reading"]) for t in conflict}}
    (out / "redundancy").mkdir(parents=True, exist_ok=True)
    (out / "redundancy/residuals.json").write_text(json.dumps(resid, indent=1))
    (out / "redundancy/summary.json").write_text(json.dumps(result, indent=1))
    return result


def usefulness(cfg: dict, out: Path) -> dict:
    rows = stats.load_rows(W / "runs/rc365_category", cfg["eval_runs"])
    result = stats.run_all(rows, cfg)
    (out / "usefulness").mkdir(parents=True, exist_ok=True)
    (out / "usefulness/summary.json").write_text(json.dumps(result, indent=1))
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/rc365/s7_1/analysis.yaml")
    ap.add_argument("--part", choices=["redundancy", "usefulness"], required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = W / cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    res = (redundancy if args.part == "redundancy" else usefulness)(cfg, out)
    print(json.dumps(res.get("reading", res.get("main")), indent=1))


if __name__ == "__main__":
    main()
