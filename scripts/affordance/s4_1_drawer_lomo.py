"""S4-1 development check for the drawer frame (CPU): leave one handle MODEL out of the pretrain sources, build
the model
from the rest, and judge it on the left-out model's own grasps. The three frame modes (`part`, `centered`,
`centered_length`) are compared here, on pretrain only; the target split and S4-0's shapes are not read.

  "$RC365_PYTHON" scripts/affordance/s4_1_drawer_lomo.py --config configs/affordance/s4_1_category.yaml
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from affordance_vla.affordance import category as cat
from affordance_vla.affordance import category_check as chk
from affordance_vla.config import load_config
from affordance_vla.plan.interaction_labels import Grasp
from affordance_vla.sim import rc365_category_data as data
from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.object_surface import Surface

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    d = cfg["drawer"]
    extract = work / cfg["extract"]
    ds = rc.dataset_dir(work / cfg["data_root"], d["task"], d["source_split"])
    models = data.handle_models(ds, extract, d["source_split"], d["task"])
    rows = data.part_touch_rows(work, extract, d["source_split"], d["task"], models)
    cache = work / cfg["out"] / "model" / "drawer_surfaces"
    surfaces = {p.stem: Surface(np.load(p)["points"], np.load(p)["normals"]) for p in cache.glob("*.npz")}
    sources = data.drawer_sources(rows, surfaces)
    result = {}
    for mode in cat.FRAME_MODES:
        outs, errs = {}, {}
        for held in sources:
            rest = [s for s in sources if s.name != held.name]
            model = cat.build_model("drawer_handle", rest, frame_mode=mode)
            eye, zero = np.eye(3), np.zeros(3)
            geom = cat.InstanceGeometry(held.name, held.surface, eye, zero, eye, zero)
            grasps = [Grasp(g.centre, g.closing, g.approach) for g in held.grasps]
            outs[held.name] = chk.instance_outcomes(model, geom, grasps, None)
            errs[held.name] = chk.label_errors(model, geom, grasps, None)
        rep = chk.report(outs)
        lab = chk.label_summary(errs)
        result[mode] = {
            "pooled": rep["pooled"],
            "failing_models": len(rep["failing"]),
            "models": len(outs),
            "label": lab["pooled"],
        }
        print("   label:", json.dumps(lab["pooled"]), flush=True)
        p = rep["pooled"]
        print(
            mode,
            "pooled landing %.3f axis %.1f deg, %d/%d models under the line"
            % (p["landing"], p["axis_deg"], len(rep["failing"]), len(outs)),
            flush=True,
        )
    out = work / cfg["out"] / "transfer"
    out.mkdir(parents=True, exist_ok=True)
    (out / "drawer_lomo_pretrain.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
