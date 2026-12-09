"""S1-1 v3 round trip: true maps (every labelled instance of a frame) -> decode -> candidates matched to every target.

Input: <run>/samples/<name>/<frame>/ from gen_labels.py with `all_instances` (views, targets.json). Per frame, variant
the decoder runs once; each true target (source demo = the demonstrated one, template = placed by the kind's template)
gets the candidate matched to it (same kind, nearest within 10 cm, one-to-one) or counts as a miss; each frame gets
recall / precision / was the named target found and ranked first. Variants: pixel / 16 px, 2D layers / + 3D layers, one
view / two, and each of them reading the contact-depth layer (`*_cd`).

Writes <run>/roundtrip/: target_rows.csv, frame_rows.csv, summary.csv (medians, hit rates by variant / frame / source /
subset / group), templates.json (the fit of the fields that are not in the map), roundtrip_config.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
from pathlib import Path

from roundtrip import tags

from affordance_vla.affordance import io as aio
from affordance_vla.affordance import record as rec
from affordance_vla.affordance import tables as tb
from affordance_vla.affordance.evaluate import ALL_VARIANTS
from affordance_vla.affordance.evaluate_scene import evaluate_scene
from affordance_vla.affordance.templates import fit_templates, save_templates
from affordance_vla.config import load_config, resolved

REPO = Path(__file__).resolve().parents[2]
CAMERAS = ("robot0_agentview_left", "robot0_agentview_right")
GROUP_VARIANTS = (  # the variants broken down by kind / split / task (the others only as totals)
    "pixel",
    "pixel_cd",
    "pixel_1view",
    "pixel_1view_cd",
    "pixel_3d_cd",
    "patch16",
    "patch16_offset",
    "patch16_offset_cd",
)
GAP_BINS = ((0.01, "<=1cm"), (0.03, "<=3cm"), (0.10, "<=10cm"))


def gap_bin(gaps: list) -> str:
    """How far the true contact is behind (or in front of) the visible surface in the view that sees it best."""
    seen = [g for g in gaps if g is not None]
    if not seen:
        return "no view"
    return next((name for limit, name in GAP_BINS if min(seen) <= limit), ">10cm")


def load_frame(d: Path):
    views = [aio.load_view(d / f"view_{c}.npz") for c in CAMERAS]
    data = json.loads((d / "targets.json").read_text())
    targets = [
        {
            "record": rec.Record.from_dict(t["record"]),
            "kind": t["kind"],
            "source": t["source"],
            "named": t["named"],
            "inst": t["inst"],
            "contact_on_target": t["contact_on_target"],
            "gap_bin": gap_bin(t["contact_depth_gap_m"]),
            "pixels": t["target_pixels"],
            "model": t["record"]["part"].get("model", ""),
        }
        for t in data["targets"]
    ]
    return views, targets, rec.load(d / "truth.json")


def tag_target(t: dict, named: rec.Record, splits: dict) -> dict:
    """Split tags of a target: the kitchen of its sample; the instance for parts (by model name) and for the
    demonstrated object (by its instance split); a template object's instance is not known: only its kitchen counts."""
    kitchen = named.meta["layout_id"] in set(splits["unseen_layouts"])
    if t["kind"].startswith("object:"):
        inst = bool(t["named"]) and named.meta.get("instance_split") == splits["unseen_instance_split"]
    else:
        inst = t["model"] in set(splits["heldout_part_models"])
    group = {(0, 0): "seen", (1, 0): "unseen_kitchen", (0, 1): "unseen_instance", (1, 1): "unseen_both"}
    return {"unseen_kitchen": int(kitchen), "unseen_instance": int(inst), "split": group[(int(kitchen), int(inst))]}


def rows_of(args) -> tuple[list[dict], list[dict]]:
    d, templates, splits = args
    views, targets, named = load_frame(d)
    frame_name = d.name
    base = {"sample": d.parent.name, "frame": frame_name, "task": named.meta["task"]}
    frame_rows, target_rows = [], []
    for variant_name, variant in ALL_VARIANTS.items():
        frame, rows = evaluate_scene(views, targets, templates, variant)
        frame_rows.append(base | {"variant": variant_name} | frame)
        for t, row in zip(targets, rows):
            extra = {"gap_bin": t["gap_bin"], "pixels": max(t["pixels"]), "model": t["model"]}
            target_rows.append(base | {"variant": variant_name} | tag_target(t, named, splits) | extra | row)
    return frame_rows, target_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = sorted({k for r in rows for k in r})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def subsets(rows: list[dict]):
    return (
        ("all", rows),
        ("on1", [r for r in rows if r["views_on_target"] >= 1]),
        ("on2", [r for r in rows if r["views_on_target"] == 2]),
    )


def summary_rows(target_rows: list[dict], frame_rows: list[dict]) -> list[dict]:
    out = []
    for variant in ALL_VARIANTS:
        vt = [r for r in target_rows if r["variant"] == variant]
        for frame in sorted({r["frame"] for r in vt}):
            ft = [r for r in vt if r["frame"] == frame]
            for source in ("all", "demo", "template"):
                st = ft if source == "all" else [r for r in ft if r["source"] == source]
                for subset, sel in subsets(st):
                    out.append(
                        {
                            "variant": variant,
                            "frame": frame,
                            "source": source,
                            "subset": subset,
                            "group_type": "all",
                            "group": "all",
                        }
                        | tb.summarise(sel)
                    )
                    if variant not in GROUP_VARIANTS or subset != "on1":
                        continue
                    for gt in ("kind", "split", "task", "gap_bin"):
                        for key, grp in tb.group_by(sel, (gt,)).items():
                            out.append(
                                {
                                    "variant": variant,
                                    "frame": frame,
                                    "source": source,
                                    "subset": subset,
                                    "group_type": gt,
                                    "group": key[0],
                                }
                                | tb.summarise(grp)
                            )
            fr = [r for r in frame_rows if r["variant"] == variant and r["frame"] == frame]
            out.append(
                {
                    "variant": variant,
                    "frame": frame,
                    "source": "frames",
                    "subset": "all",
                    "group_type": "all",
                    "group": "all",
                }
                | tb.summarise_frames(fr)
            )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--splits", default="configs/affordance/splits_v1.yaml")
    ap.add_argument("--out", default=None, help="default: <run>/roundtrip")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="only the first N frames (a quick check)")
    args = ap.parse_args()
    run = Path(args.run)
    out = Path(args.out) if args.out else run / "roundtrip"
    out.mkdir(parents=True, exist_ok=True)
    splits = load_config(REPO / args.splits)
    dirs = sorted(p.parent for p in (run / "samples").glob("*/*/targets.json"))[: args.limit or None]
    truths = [(d, rec.load(d / "truth.json")) for d in dirs]
    fit = [t for d, t in truths if tags(t, splits)["split"] == "seen" and sum(t.meta["contact_on_target"]) >= 1]
    templates = fit_templates(fit)  # widths, joint rules, travel: from the demonstrated targets of seen samples only
    save_templates(templates, out / "templates.json")
    cfg = {"splits": splits, "variants": ALL_VARIANTS, "fit_frames": len(fit), "frames": len(dirs)}
    (out / "roundtrip_config.json").write_text(json.dumps(resolved(cfg, args.splits, [], REPO), indent=1))
    with mp.get_context("spawn").Pool(args.workers) as pool:
        parts = pool.map(rows_of, [(d, templates, splits) for d in dirs], chunksize=2)
    frame_rows = [r for fr, _ in parts for r in fr]
    target_rows = [r for _, tr in parts for r in tr]
    write_csv(out / "frame_rows.csv", frame_rows)
    write_csv(out / "target_rows.csv", target_rows)
    write_csv(out / "summary.csv", summary_rows(target_rows, frame_rows))
    print(f"{len(dirs)} frames, {len(frame_rows)} frame rows, {len(target_rows)} target rows -> {out}")


if __name__ == "__main__":
    main()
