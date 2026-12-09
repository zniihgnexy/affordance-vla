"""S4-1 review pack R1: the instance pages and the counterfactual pages (server, CPU only).

The selection rules are fixed here, before any figure is looked at:
  * instance pages: every instance (mug asset / handle model) of the target split that
    `s4_1_gen_labels.py --split target --per-instance 4` labelled; the page draws its first 4 demonstrations in
    episode order (the first in full);
  * counterfactual pages: per platform and variant family, the first 2 kept samples and the first 2 failed attempts in
    (source episode, variant) order.
`--stage select` writes `review/selection.json` (and the table of all instances and samples, drawn or not),
`--stage frames` (robocasa365 env) renders the replay keyframes of the selected failed attempts, `--stage pages`
(affordance-vla env) draws the pages into `report/media/s4_1_category/`.

  "$RC365_PYTHON" scripts/affordance/s4_1_review_figures.py \\
      --config configs/affordance/s4_1_category.yaml --stage frames
  /data/xinyizheng/envs/affordance-vla/bin/python scripts/affordance/s4_1_review_figures.py --config ... --stage pages
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from affordance_vla.config import load_config

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"
MEDIA = REPO / "report/media/s4_1_category"
FAMILIES = {"CoffeeSetupMug": ("azimuth_deg", "shift_m"), "OpenDrawer": ("slide_m",)}
KIND = {"CoffeeSetupMug": "mug_handle", "OpenDrawer": "drawer_handle"}
N_OK, N_FAIL = 2, 2
KEY_LEAD, KEY_POST = 30, 40  # steps before / after the closing command (1.5 s, 2 s)


def attempts(out: Path) -> list[dict]:
    return [r for p in sorted((out / "counterfactual/attempts").glob("*/*.json")) for r in json.loads(p.read_text())]


def select(out: Path) -> dict:
    rows = attempts(out)
    chosen: dict[str, dict] = {}
    for task, fams in FAMILIES.items():
        for fam in fams:
            mine = sorted(
                (r for r in rows if r["task"] == task and r["family"] == fam and "success" in r),
                key=lambda r: r["sample"],
            )
            ok = [r["sample"] for r in mine if r.get("kept")][:N_OK]
            bad = [r["sample"] for r in mine if not r["success"]][:N_FAIL]
            chosen[f"{task}/{fam}"] = {
                "kept": ok,
                "failed": bad,
                "n_tried": len(mine),
                "n_kept": sum(1 for r in mine if r.get("kept")),
                "note": "" if ok and bad else "no " + ("kept sample" if not ok else "failed attempt") + " in this cell",
            }
    table = {r["sample"]: {"kept": bool(r.get("kept")), "tried": "success" in r, "drawn": False} for r in rows}
    for cell in chosen.values():
        for s in cell["kept"] + cell["failed"]:
            table[s]["drawn"] = True
    return {"rule": __doc__.split("\n\n")[1].strip(), "cells": chosen, "table": table}


def frames_stage(cfg: dict, work: Path, out: Path) -> None:
    """Replay the selected failed attempts and keep four keyframes and the gripper path of each (robocasa365 env)."""
    from affordance_vla.sim import rc365_cf_data as cfdata
    from affordance_vla.sim import robocasa365 as rc

    sel = json.loads((out / "counterfactual/review/selection.json").read_text())
    rows = {r["sample"]: r for r in attempts(out)}
    dest = out / "counterfactual/review/failed_frames"
    dest.mkdir(parents=True, exist_ok=True)
    envs = {}
    for cell in sel["cells"].values():
        for sid in cell["failed"]:
            r = rows[sid]
            ds = rc.dataset_dir(work / cfg["data_root"], r["task"], "pretrain")
            env = envs.get(r["task"]) or envs.setdefault(r["task"], rc.make_env(ds))
            z = np.load(out / "counterfactual/failed" / r["task"] / f"{sid}.npz")
            src = rc.load_episode(ds, r["source_episode"], actions=False)
            episode = {"states": z["states"], "actions": z["actions"], "model": src["model"], "ep_meta": src["ep_meta"]}
            close = int(np.argmax(z["actions"][:, 6] > 0)) if (z["actions"][:, 6] > 0).any() else len(z["actions"]) // 2
            keys = [
                int(np.clip(s, 0, len(z["actions"]) - 1))
                for s in (close - KEY_LEAD, close, close + KEY_POST, len(z["actions"]) - 1)
            ]
            rep = cfdata.replay_render(env, episode, only=set(keys))
            frames = np.stack([rep["frames"]["robot0_agentview_left"][i] for i in range(len(keys))])
            np.savez_compressed(
                dest / f"{sid}.npz",
                frames=frames,
                keys=np.asarray(keys),
                state=rep["state"],
                actions=z["actions"],
                success=rep["success"],
            )
            print("frames", sid, keys, flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--stage", required=True, choices=("select", "frames", "pages"))
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    out = work / cfg["out"]
    review = out / "counterfactual/review"
    review.mkdir(parents=True, exist_ok=True)
    if args.stage == "select":
        sel = select(out)
        (review / "selection.json").write_text(json.dumps(sel, indent=1))
        print(json.dumps({k: {a: b for a, b in v.items() if a != "kept"} for k, v in sel["cells"].items()}, indent=1))
    elif args.stage == "frames":
        frames_stage(cfg, work, out)
    else:
        from affordance_vla.viz.category_review import draw_pages

        draw_pages(cfg, work, out, MEDIA)


if __name__ == "__main__":
    main()
