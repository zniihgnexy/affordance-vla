"""S1-1 round trip: true maps -> deterministic decode -> record, compared field by field with the true record.

Reads the samples of `gen_labels.py`, tags every sample seen / unseen (kitchen, instance) by splits_v1.yaml,
fits the templates on the fully seen samples, decodes every sample in every variant (pixel / 16-px patch, 2D layers /
with the optional 3D layers, two views / one) and writes rows and tables. Pure numpy: runs anywhere.

  python scripts/affordance/roundtrip.py --run $W/runs/affordance_module/s1_1_labels_v2 [--workers 12]
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
from pathlib import Path

from affordance_vla.affordance import io as aio
from affordance_vla.affordance import record as rec
from affordance_vla.affordance import tables as tb
from affordance_vla.affordance.evaluate import VARIANTS, evaluate_sample
from affordance_vla.affordance.templates import fit_templates, save_templates
from affordance_vla.config import load_config, resolved

REPO = Path(__file__).resolve().parents[2]
CAMERAS = ("robot0_agentview_left", "robot0_agentview_right")


def tags(truth: rec.Record, splits: dict) -> dict:
    m = truth.meta
    is_object = truth.part.role.startswith("object:")
    unseen_kitchen = m["layout_id"] in set(splits["unseen_layouts"])
    if is_object:
        unseen_instance = m.get("instance_split") == splits["unseen_instance_split"]
    else:
        unseen_instance = (truth.part.model or truth.part.id) in set(splits["heldout_part_models"])
    group = {(0, 0): "seen", (1, 0): "unseen_kitchen", (0, 1): "unseen_instance", (1, 1): "unseen_both"}
    return {
        "unseen_kitchen": int(unseen_kitchen),
        "unseen_instance": int(unseen_instance),
        "split": group[(int(unseen_kitchen), int(unseen_instance))],
    }


def load_sample(d: Path):
    return [aio.load_view(d / f"view_{c}.npz") for c in CAMERAS], rec.load(d / "truth.json")


def rows_of(args) -> list[dict]:
    d, templates, splits = args
    views, truth = load_sample(d)
    base = {
        "sample": d.name,
        "category": truth.part.role,
        "task": truth.meta["task"],
        **tags(truth, splits),
        "views_on_target": int(sum(truth.meta["contact_on_target"])),
        "visible_any": int(any(truth.meta["contact_visible"])),
        "model": truth.part.model,
    }
    return [base | {"variant": name} | evaluate_sample(views, truth, templates, v) for name, v in VARIANTS.items()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--splits", default="configs/affordance/splits_v1.yaml")
    ap.add_argument("--out", default=None, help="default: <run>/roundtrip_v1")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="only the first N samples (a quick check)")
    args = ap.parse_args()
    run = Path(args.run)
    out = Path(args.out) if args.out else run / "roundtrip_v1"
    out.mkdir(parents=True, exist_ok=True)
    splits = load_config(REPO / args.splits)
    dirs = sorted(p.parent for p in (run / "samples").glob("*/truth.json"))[: args.limit or None]
    truths = [rec.load(d / "truth.json") for d in dirs]
    fit = [t for t in truths if tags(t, splits)["split"] == "seen" and sum(t.meta["contact_on_target"]) >= 1]
    templates = fit_templates(fit)
    save_templates(templates, out / "templates.json")
    (out / "roundtrip_config.json").write_text(
        json.dumps(
            resolved({"splits": splits, "variants": VARIANTS, "fit_samples": len(fit)}, args.splits, [], REPO), indent=1
        )
    )
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = [r for chunk in pool.map(rows_of, [(d, templates, splits) for d in dirs], chunksize=4) for r in chunk]
    keys = sorted({k for r in rows for k in r})
    with open(out / "rows.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for variant in VARIANTS:
        vr = [r for r in rows if r["variant"] == variant]
        for subset, sel in (
            ("all", vr),
            ("on1", [r for r in vr if r["views_on_target"] >= 1]),
            ("on2", [r for r in vr if r["views_on_target"] == 2]),
        ):
            for gk in (("category",), ("split",), ("task",)):
                for key, grp in tb.group_by(sel, gk).items():
                    summary[f"{variant}|{subset}|{gk[0]}={key[0]}"] = tb.summarise(grp)
            summary[f"{variant}|{subset}|all"] = tb.summarise(sel)
    (out / "tables.json").write_text(json.dumps(summary, indent=1))
    print(f"{len(dirs)} samples, {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
