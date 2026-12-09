"""S4-1: build the category models (mug handle, drawer handle) from the pretrain demonstrations (server, CPU only).

Writes <out>/model/{mug_handle,drawer_handle}.npz and <out>/model/build.json. The mug model needs no simulator
(extraction
surfaces); the drawer model reads each handle model's surface from one scene per model.

  source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
  "$RC365_PYTHON" scripts/affordance/s4_1_build_models.py --config configs/affordance/s4_1_category.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path

import numpy as np

from affordance_vla.affordance import category as cat
from affordance_vla.config import load_config, resolved
from affordance_vla.sim import rc365_category_data as data
from affordance_vla.sim import robocasa365 as rc

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"


def build_mug(cfg: dict, work: Path, out: Path) -> dict:
    m = cfg["mug"]
    sources = data.mug_sources(work, work / cfg["extract"], m["source_split"], m["category"])
    model = cat.build_model(m["kind"], sources, info={"sources": [s.name for s in sources]})
    cat.save_model(model, out / "mug_handle.npz")
    return {"sources": len(sources), "grasps": model.field.grasps, "handle_reference": model.handle_reference}


def build_drawer(cfg: dict, work: Path, out: Path) -> dict:
    d = cfg["drawer"]
    extract = work / cfg["extract"]
    ds = rc.dataset_dir(work / cfg["data_root"], d["task"], d["source_split"])
    models = data.handle_models(ds, extract, d["source_split"], d["task"])
    rows = data.part_touch_rows(work, extract, d["source_split"], d["task"], models)
    surfaces = data.drawer_surfaces(
        work, extract, ds, d["source_split"], d["task"], models, out / "drawer_surfaces", d["surface_points"]
    )
    sources = data.drawer_sources(rows, surfaces)
    motion = np.mean([r.motion for r in rows], axis=0)
    model = cat.build_model(
        d["kind"],
        sources,
        motion_part=motion,
        info={"handle_models": [s.name for s in sources]},
        frame_mode=d["frame_mode"],
    )
    cat.save_model(model, out / "drawer_handle.npz")
    return {
        "episodes": len(rows),
        "handle_models": len(sources),
        "grasps": model.field.grasps,
        "motion_part": model.motion_part.tolist(),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--only", choices=["mug", "drawer"], default=None)
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    out = work / cfg["out"] / "model"
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True
    ).stdout.strip()
    (out / "build_config.json").write_text(json.dumps(resolved(cfg, args.config, args.set, REPO), indent=2))
    summary = {"commit": commit}
    if args.only in (None, "mug"):
        summary["mug_handle"] = build_mug(cfg, work, out)
    if args.only in (None, "drawer"):
        summary["drawer_handle"] = build_drawer(cfg, work, out)
    (out / "build.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
