"""R0 review, step 3 (server, CPU, numpy only): the small data bundle the notebook reads, so that it runs on the Mac
without the NAS (see `affordance_vla/viz/r0_data.py` for the layout).

Reads (all read only) the frames, plans and closed-loop rows of S3-2, the true-plan run of S2-2 (same seeds), the
recomputed maps and the replays of this review, and writes `<out>/`. Depth is kept as float16 (millimetre accuracy at
these ranges); nothing else is rounded.

  source envs/server/project_env.sh
  PYTHONPATH=$PWD python scripts/report/r0_make_bundle.py --out $W/runs/affordance_module/s3_v_review_v1/bundle
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

from affordance_vla.viz.r0_numbers import map_check
from affordance_vla.viz.r0_select import A_INDICES, B_CAP, build_table, empty_cells, select

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
AM = W / "runs/affordance_module"
S32 = AM / "s3_2_end_to_end_v1"
PRED_ROWS = S32 / "closed_loop/s3_2_F_4000_pred_plan"
TRUE_ROWS = AM / "s2_2_injection_v1/closed_loop/s2_2_F_4000_plan_A"


def jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def dump_gz(path: Path, obj) -> None:
    """`obj` as `<path>.gz` (compact JSON, gzip): the per-episode files are most of the bundle's text."""
    path.with_name(path.name + ".gz").write_bytes(
        gzip.compress(json.dumps(obj, separators=(",", ":")).encode(), 9, mtime=0)
    )


def slim(row: dict) -> dict:
    """The episode row without the record (it is in plan.json)."""
    plan = {k: v for k, v in row["plan"].items() if k not in ("record",)}
    return row | {"plan": plan}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--maps",
        type=Path,
        default=AM / "s3_v_review_v1/maps_gpu/cuda_bf16_text_model",
        help="a recomputed-maps folder (`r0_recompute_maps.py`, with its compare.json): the maps of the drawn episodes that match "
        "their saved plan within 1 mm are put into the bundle; the others are not drawn and the table says why",
    )
    ap.add_argument("--replay", type=Path, default=AM / "s3_v_review_v1/replay")
    args = ap.parse_args()
    pred = jsonl(PRED_ROWS / "episodes.jsonl")
    true = [r for r in jsonl(TRUE_ROWS / "episodes.jsonl") if r["plan_given"] == "true" and r["index"] < 10]
    table = select(build_table(pred, true))
    compare = args.maps / "compare.json"
    checks = {r["id"]: map_check(r) for r in json.loads(compare.read_text())} if compare.exists() else {}
    for row in table:
        if row["id"] in checks:
            row["map_check"] = checks[row["id"]]
    by_id = {f"{r['task']}_{r['seed']}": r for r in pred}
    true_by = {(r["task"], r["index"]): r for r in true}
    args.out.mkdir(parents=True, exist_ok=True)
    for row in table:
        i = row["id"]
        d = args.out / "episodes" / i
        d.mkdir(parents=True, exist_ok=True)
        z = dict(np.load(S32 / "frames" / f"{i}.npz"))
        if row["drawn"]:  # the depth is read by the 3D panel only
            z["depth"] = z["depth"].astype(np.float16)
        else:
            del z["depth"]
        np.savez_compressed(d / "frames.npz", **z)
        dump_gz(d / "plan.json", json.loads((S32 / "plans" / f"{i}.json").read_text()))
        if row["drawn"] and checks.get(i, {}).get("ok") and (args.maps / f"{i}.npz").exists():
            shutil.copy(args.maps / f"{i}.npz", d / "maps.npz")
        dump_gz(d / "pred.json", slim(by_id[i]))
        dump_gz(d / "true.json", true_by[(row["task"], row["index"])])
        for plan in ("map", "true"):
            for name in (f"traj_{plan}.npz",):
                src = args.replay / row["task"] / f"{i}_{plan}_traj.npz"
                if src.exists():
                    shutil.copy(src, d / name)
            folder = (PRED_ROWS if plan == "map" else TRUE_ROWS) / "states" / f"{row['task']}_A_true_{row['index']:03d}"
            if (folder / "episode.json").exists():
                queries = json.loads((folder / "episode.json").read_text())["plan_queries"]
                dump_gz(d / f"queries_{plan}.json", queries)
    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True
    ).stdout.strip()
    index = {
        "table": table,
        "rule": {"A_indices": A_INDICES, "B_cap_per_task": B_CAP, "states_indices": 3},
        "empty_cells": empty_cells(table),
        "head": pred[0]["plan"]["head"],
        "source_runs": {
            "pred": str(PRED_ROWS.relative_to(W)),
            "true": str(TRUE_ROWS.relative_to(W)),
            "frames": str(S32.relative_to(W)),
        },
        "bundle_commit": commit,
    }
    (args.out / "index.json").write_text(json.dumps(index, indent=1))
    variants = {
        d.name: json.loads((d / "compare.json").read_text())
        for folder in (AM / "s3_v_review_v1/maps", AM / "s3_v_review_v1/maps_gpu")
        for d in sorted(folder.glob("*_text_*"))
        if (d / "compare.json").exists()
    }
    if variants:
        (args.out / "consistency.json").write_text(json.dumps(variants))
    total = sum(f.stat().st_size for f in args.out.rglob("*") if f.is_file())
    print(f"{len(table)} episodes, {sum(r['drawn'] for r in table)} drawn, {total / 1e6:.1f} MB in {args.out}")


if __name__ == "__main__":
    main()
