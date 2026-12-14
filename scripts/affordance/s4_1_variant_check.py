"""S4-1: the transfer check on S4-0's new shapes (server, CPU only, no simulator).

Reads `conditions.yaml` of S4-0 (AFFO-62; pass the file of a read-only checkout, `--conditions`) and, per cell:
  * `scale` (mug) / `handle_scale` (drawer): every pretrain instance is stretched by the cell's factors; the model
    is rebuilt WITHOUT that instance (leave-one-instance-out, the AFFO-63 alignment unchanged) and carried to the
    stretched instance; the reference grasps are the instance's own demonstrated grasps stretched the same way
    (inference: a stretched demonstration, not a demonstration on the stretched object).
  * `instance` (mug_8) and `handles` (held-out handle models): these instances have demonstrations in the target split;
    their rows are those of `s4_1_transfer_check.py` (read from <out>/transfer), with the model from pretrain only.
    A handle model without any demonstration has no reference grasp and is listed as such.
The pass line is AFFO-15's (landing >= 0.8, closing-axis median <= 20 degrees), per instance and pooled per cell.
Writes <out>/transfer/s4_0_variants.json.

  source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
  python scripts/affordance/s4_1_variant_check.py --config configs/affordance/s4_1_category.yaml \\
      --conditions <S4-0 checkout>/configs/rc365/s4_0/conditions.yaml
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from affordance_vla.affordance import category as cat
from affordance_vla.affordance import category_check as chk
from affordance_vla.affordance.category_map import CategoryGrasp, CategorySource
from affordance_vla.config import load_config
from affordance_vla.plan.category_frame import fit_frame
from affordance_vla.plan.interaction_labels import Grasp
from affordance_vla.sim import rc365_category_data as data
from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.object_surface import Surface

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"


def _unit(v: np.ndarray) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-9)


def stretch(source: CategorySource, factors: np.ndarray, refit: bool) -> CategorySource:
    """The source stretched by per-axis `factors` about its body origin: surface, normals (inverse-transpose), grasp
    centres, closing/approach/path directions; robot positions stay (a world position)."""
    inv = 1.0 / factors
    pts = source.surface.points * factors
    nrm = np.array([_unit(n * inv) for n in source.surface.normals])
    grasps = tuple(
        CategoryGrasp(g.centre * factors, _unit(g.closing * factors), _unit(g.approach * factors), g.path)
        for g in source.grasps
    )
    surface = Surface(pts, nrm)
    frame = fit_frame(pts, _unit(source.frame.rotation[2] * factors)) if refit else source.frame
    return replace(source, surface=surface, frame=frame, grasps=grasps)


def geom_of(source: CategorySource) -> cat.InstanceGeometry:
    eye, zero = np.eye(3), np.zeros(3)
    return cat.InstanceGeometry(source.name, source.surface, eye, zero, eye, zero, source.frame.rotation[2])


def leave_one_out_rows(kind: str, sources: list, factors: np.ndarray, build_kwargs: dict, is_mug: bool) -> dict:
    """Outcomes of every source stretched by `factors` and judged by the model built from the other sources."""
    outs, shapes = {}, {}
    for held in sources:
        rest = [s for s in sources if s.name != held.name]
        model = cat.build_model(kind, rest, **build_kwargs)
        s = stretch(held, factors, refit=is_mug)
        grasps = [Grasp(g.centre, g.closing, g.approach) for g in s.grasps]
        outs[s.name.split("/")[-1]] = chk.instance_outcomes(model, geom_of(s), grasps, list(s.robot) or None)
        up = s.frame.rotation[2] if is_mug else None
        shapes[s.name.split("/")[-1]] = chk.shape_params(s.surface.points, up)
    rep = chk.report(outs)
    for name, r in rep["per_instance"].items():
        r["shape"] = shapes[name]
    return rep


def mug_sources(cfg: dict, work: Path) -> list:
    m = cfg["mug"]
    return data.mug_sources(work, work / cfg["extract"], m["source_split"], m["category"])


def drawer_sources(cfg: dict, work: Path, root: Path) -> list:
    d = cfg["drawer"]
    extract = work / cfg["extract"]
    ds = rc.dataset_dir(work / cfg["data_root"], d["task"], d["source_split"])
    models = data.handle_models(ds, extract, d["source_split"], d["task"])
    rows = data.part_touch_rows(work, extract, d["source_split"], d["task"], models)
    cache = root / "model" / "drawer_surfaces"
    surfaces = {p.stem: Surface(np.load(p)["points"], np.load(p)["normals"]) for p in cache.glob("*.npz")}
    return data.drawer_sources(rows, surfaces)


def target_rows(root: Path, kind: str, names: list[str]) -> dict:
    """Rows of the target-split transfer check for the instances a cell names (None: no reference grasps)."""
    rep = json.loads((root / "transfer" / f"{kind}_target_check.json").read_text())
    per = rep["per_instance"]
    rows = {n: per.get(n) for n in names}
    have = {n: r for n, r in rows.items() if r}
    return {
        "per_instance": have,
        "no_reference_grasps": [n for n, r in rows.items() if not r],
        "failing": {n: r["missed"] for n, r in have.items() if not r["passed"]},
        "line": rep["line"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--conditions", required=True, help="configs/rc365/s4_0/conditions.yaml of a read-only checkout")
    ap.add_argument("--s4_0-commit", default="unknown", dest="s40_commit")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    root = work / cfg["out"]
    conditions = yaml.safe_load(Path(args.conditions).read_text())
    result: dict = {"conditions": args.conditions, "s4_0_commit": args.s40_commit, "cells": {}}
    mugs, handles = mug_sources(cfg, work), drawer_sources(cfg, work, root)
    # control: the same procedure without stretching, so that a drop is read against the leave-one-out level itself
    conditions["platforms"]["M"]["cells"]["control_unscaled"] = {"scale": [1.0, 1.0, 1.0]}
    conditions["platforms"]["D"]["cells"]["control_unscaled"] = {"handle_scale": [1.0, 1.0, 1.0]}
    for platform, spec in conditions["platforms"].items():
        for name, cell in spec["cells"].items():
            label = f"{platform}_{name}"
            if platform == "M" and cell.get("scale"):
                rep = leave_one_out_rows("mug_handle", mugs, np.asarray(cell["scale"], float), {}, True)
                rep["method"] = "pretrain mugs stretched, leave-one-instance-out, stretched demonstrated grasps"
            elif platform == "D" and cell.get("handle_scale"):
                kw = {"frame_mode": cfg["drawer"]["frame_mode"], "motion_part": np.array([0.0, -1.0, 0.0])}
                rep = leave_one_out_rows("drawer_handle", handles, np.asarray(cell["handle_scale"], float), kw, False)
                rep["method"] = "pretrain handle models stretched, leave-one-model-out, stretched touches"
            elif cell.get("instance"):
                rep = target_rows(root, "mug_handle", [cell["instance"].split("/")[-1]])
                rep["method"] = "target-split demonstrations (model from pretrain only)"
            elif cell.get("handles"):
                rep = target_rows(root, "drawer_handle", list(cell["handles"]))
                rep["method"] = "target-split demonstrations (model from pretrain only)"
            else:
                continue
            rep["cell"] = cell
            result["cells"][label] = rep
            pooled = rep.get("pooled")
            print(label, rep["method"])
            if pooled:
                print(
                    "  pooled landing %.3f axis %.1f deg grasps %d"
                    % (pooled["landing"], pooled["axis_deg"], pooled["grasps"])
                )
            print("  failing:", rep["failing"], "| no reference grasps:", rep.get("no_reference_grasps", []))
    out = root / "transfer" / "s4_0_variants.json"
    out.write_text(json.dumps(result, indent=1, default=float))
    print("wrote", out)


if __name__ == "__main__":
    main()
