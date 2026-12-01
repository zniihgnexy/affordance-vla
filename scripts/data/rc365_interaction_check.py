"""Checks 1-3 of the 3D interaction descriptor (AFFO-32): can the sphere around the gripper represent the action?

1. leave-one-kitchen-out retrieval of the action type inside the pretrain events (and the choice of the sphere radius);
2. transfer: pretrain events are the gallery, target events (unseen instances or kitchens) the queries;
3. prediction of the closing line, the motion after contact and the action type from an approach moment.
Each is run for the descriptor and for plan-only controls. Nothing is fitted on the target split. Reads the events of
scripts/data/rc365_interaction_extract.py; writes results.json and results.md under <out>. CPU only.

  /data/xinyizheng/envs/starvla/bin/python scripts/data/rc365_interaction_check.py \\
      --config configs/rc365_interaction/check.yaml [--set radii=[0.05,0.1]]
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np

from affordance_vla.analysis import interaction_run as run
from affordance_vla.analysis import interaction_table as tab
from affordance_vla.analysis.interaction_report import check_markdown
from affordance_vla.config import load_config, resolved

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"
SELECTION_SET = "s1_to_s4"  # the sets the radius is chosen on (pretrain leave-one-kitchen-out, mean over families)
SETS3 = {
    "plan_app": ["plan_app"],
    "s1": ["s1"],
    "s1_to_s4": ["s1", "s2", "s3", "s4"],
    "s5_back": ["s5"],
    "s1_to_s5_back": ["s1", "s2", "s3", "s4", "s5"],
    "plan_app_s1_to_s4": ["plan_app", "s1", "s2", "s3", "s4"],
    "plan_app_s1_to_s5_back": ["plan_app", "s1", "s2", "s3", "s4", "s5"],
}


def family_masks(store: tab.Store, families: dict) -> dict[str, np.ndarray]:
    return {name: store.data["kind"] == spec["kind"] for name, spec in families.items()}


def approach_targets(store: tab.Store, k: int, pre: np.ndarray, tgt: np.ndarray) -> dict:
    d = store.data
    return {
        "closing_train": d[f"target_closing_{k}"][pre],
        "closing_test": d[f"target_closing_{k}"][tgt],
        "motion_train": d[f"target_motion_{k}"][pre],
        "motion_test": d[f"target_motion_{k}"][tgt],
    }


def with_alias(table, k: int):
    return replace(table, blocks={**table.blocks, "plan_app": table.blocks[f"plan_app_{k}"]})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config if not Path(args.config).is_absolute() else args.config, args.set)
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    out = work / cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "store.npz"
    if cache.exists():
        store = tab.load_store(cache)
    else:
        folders = cfg["interaction"] if isinstance(cfg["interaction"], list) else [cfg["interaction"]]
        groups = json.loads((work / cfg["object_groups"]).read_text())["groups"] if cfg.get("object_groups") else None
        store = tab.build_store(
            [work / f for f in folders],
            work / cfg["extract"],
            tuple(cfg["radii"]),
            cfg["cells"],
            cfg["point_count"],
            cfg["workers"],
            cfg.get("kinds"),
            groups,
            cfg.get("object_frame_labels", False),
        )
        tab.save_store(cache, store)
    pre, tgt = store.data["split"] == "pretrain", store.data["split"] == "target"
    families = family_masks(store, cfg["families"])
    results = {"events": len(store), "dropped_incomplete": store.dropped, "families": {}, "radius": {}}
    for r in cfg["radii"]:  # check 1 at t0 (moment 2) with the motion before and after
        tag = f"r{int(round(r * 100)):02d}"
        for fam, mask in families.items():
            table = store.table(r, 2, pre & mask)
            results["families"].setdefault(fam, {}).setdefault("check1", {})[tag] = run.check_loko(table, cfg["sets"])
            results["families"][fam].setdefault("check2", {})[tag] = run.check_transfer(
                table, store.table(r, 2, tgt & mask), cfg["sets"]
            )
    score = {
        f"r{int(round(r * 100)):02d}": float(
            np.mean(
                [
                    results["families"][fam]["check1"][f"r{int(round(r * 100)):02d}"]["sets"][SELECTION_SET][
                        "balanced_accuracy"
                    ]
                    for fam in families
                ]
            )
        )
        for r in cfg["radii"]
    }
    chosen = max(score, key=score.get)
    results["radius"] = {"score_balanced_accuracy_pretrain_loko": score, "chosen": chosen, "set": SELECTION_SET}
    r_chosen = int(chosen[1:]) / 100
    for fam, mask in families.items():
        results["families"][fam]["check3"] = {}
        for r in cfg["radii"]:
            tag = f"r{int(round(r * 100)):02d}"
            for k in cfg["approach_moments"]:
                train = with_alias(store.table(r, k, pre & mask, s5="back"), k)
                test = with_alias(store.table(r, k, tgt & mask, s5="back"), k)
                results["families"][fam]["check3"][f"{tag}_m{k}"] = run.check_predict(
                    train, test, SETS3, approach_targets(store, k, pre & mask, tgt & mask), cfg["methods"]
                )
    (out / "results.json").write_text(
        json.dumps({**results, "_source": resolved(cfg, args.config, args.set, REPO)}, indent=1)
    )
    (out / "results.md").write_text(check_markdown(results, r_chosen))
    print(out / "results.md")


if __name__ == "__main__":
    main()
