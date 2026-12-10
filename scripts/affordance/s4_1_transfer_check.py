"""S4-1: the transfer check of the category models on held-out instances (server, CPU only).

`--target extract` (default): the held-out instances of the extraction run (`check_split`: the five target mugs of
AFFO-15
with their 503 demonstrated grasps; drawer handles of the target split). Per instance and pooled: landing rate and
closing-axis median; instances under the line are listed with what they miss. Writes <out>/transfer/<name>.json.
The alignment is AFFO-18's, unchanged; nothing is tuned on the held-out instances.

  source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
  "$RC365_PYTHON" scripts/affordance/s4_1_transfer_check.py --config configs/affordance/s4_1_category.yaml
  --platform mug
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from affordance_vla.affordance import category as cat
from affordance_vla.affordance import category_check as chk
from affordance_vla.config import load_config, resolved
from affordance_vla.plan.interaction_labels import Grasp
from affordance_vla.sim import rc365_category_data as data
from affordance_vla.sim import robocasa365 as rc

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"


def geom_of(source) -> cat.InstanceGeometry:
    """A held-out source as a geometry in its own body frame (robot given per grasp)."""
    eye, zero = np.eye(3), np.zeros(3)
    return cat.InstanceGeometry(source.name, source.surface, eye, zero, eye, zero, source.frame.rotation[2])


def check_mug(cfg: dict, work: Path, model: cat.CategoryModel) -> dict:
    m = cfg["mug"]
    held = data.mug_sources(work, work / cfg["extract"], m["check_split"], m["category"])
    outs = {}
    for s in held:
        grasps = [Grasp(g.centre, g.closing, g.approach) for g in s.grasps]
        outs[s.name.split("/")[-1]] = chk.instance_outcomes(model, geom_of(s), grasps, s.robot)
    rep = chk.report(outs)
    rep["label_level"] = label_level(model, held)
    return rep


def check_drawer(cfg: dict, work: Path, model: cat.CategoryModel, out: Path) -> dict:
    """Touches of the check split, grouped by handle model; `in_sources` says whether the model had demonstrations."""
    d = cfg["drawer"]
    extract = work / cfg["extract"]
    ds = rc.dataset_dir(work / cfg["data_root"], d["task"], d["check_split"])
    models = data.handle_models(ds, extract, d["check_split"], d["task"])
    rows = data.part_touch_rows(work, extract, d["check_split"], d["task"], models)
    surfaces = data.drawer_surfaces(
        work, extract, ds, d["check_split"], d["task"], models, out / "drawer_surfaces_check", d["surface_points"]
    )
    seen = set(model.info.get("handle_models", []))
    held = data.drawer_sources(rows, surfaces)
    outs = {}
    for s in held:
        grasps = [Grasp(g.centre, g.closing, g.approach) for g in s.grasps]
        outs[s.name] = chk.instance_outcomes(model, geom_of(s), grasps, None)
    rep = chk.report(outs)
    for name, r in rep["per_instance"].items():
        r["in_sources"] = name in seen
    rep["label_level"] = label_level(model, held)
    return rep


def label_level(model: cat.CategoryModel, held: list) -> dict:
    errs = {}
    for s in held:
        grasps = [Grasp(g.centre, g.closing, g.approach) for g in s.grasps]
        robots = s.robot or None
        errs[s.name.split("/")[-1]] = chk.label_errors(model, geom_of(s), grasps, robots)
    return chk.label_summary(errs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--platform", choices=["mug", "drawer"], required=True)
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    root = work / cfg["out"]
    out = root / "transfer"
    out.mkdir(parents=True, exist_ok=True)
    kind = cfg[args.platform]["kind"]
    model = cat.load_model(root / "model" / f"{kind}.npz")
    report = check_mug(cfg, work, model) if args.platform == "mug" else check_drawer(cfg, work, model, root / "model")
    report["alignment"] = "length + ring (AFFO-18), unchanged" if args.platform == "mug" else "part frame, none"
    (out / f"{kind}_target_check_config.json").write_text(
        json.dumps(resolved(cfg, args.config, args.set, REPO), indent=2)
    )
    (out / f"{kind}_target_check.json").write_text(json.dumps(report, indent=1))
    p = report["pooled"]
    print(
        kind,
        "pooled landing %.3f axis %.1f deg grasps %d passed %s"
        % (p["landing"], p["axis_deg"], p["grasps"], p["passed"]),
    )
    for name, r in report["per_instance"].items():
        print(
            f"  {name}: landing {r['landing']:.2f} axis {r['axis_deg']:.1f} grasps {r['grasps']} passed {r['passed']}"
        )
    print("failing:", report["failing"])
    print("label level (pooled):", json.dumps(report["label_level"]["pooled"]))


if __name__ == "__main__":
    main()
