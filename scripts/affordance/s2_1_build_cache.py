"""S2-1 step 2 (CPU): the label frames -> the cache the heads train on (labels per cell, cameras, the demonstrated
record).

Reads `<labels>/samples/<name>/<frame>/`, tags every frame with its split
(seen / unseen kitchen / unseen instance / both)
and writes `<out>/cache/`: `frames.json`, `labels_{dense,grid}.npz`, `cameras.npz`, `named.npz`, `langs.json`. The
features
come from `s2_1_features.py` (GPU) and the instruction embeddings from the same script.

  source envs/server/project_env.sh; python scripts/affordance/s2_1_build_cache.py \
      --config configs/affordance/s2_1_heads.yaml
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import zlib
from pathlib import Path

import numpy as np
import yaml
from roundtrip import tags

from affordance_vla.affordance import record as rec
from affordance_vla.affordance.heads.data import GRID_PATCH
from affordance_vla.affordance.heads.targets import camera_arrays, frame_targets, load_frame
from affordance_vla.affordance.schema import sym6
from affordance_vla.config import load_config, resolved

REPO = Path(__file__).resolve().parents[2]
GRIDS = {"dense": GRID_PATCH["dense"], "grid": GRID_PATCH["grid"]}
DTYPES = {"cdepth": np.float32, "depth": np.float32, "inst": np.int16, "valid": bool, "field_ok": bool}


def part_of(name: str, split: str, seen_parts: dict) -> str:
    if split != "seen":
        return "test"
    h = zlib.crc32(name.encode()) % 100
    return "train" if h < seen_parts["train"] else "val" if h < seen_parts["train"] + seen_parts["val"] else "seen_test"


def one_frame(args):
    d, cfg, splits = args
    views, info = load_frame(d)
    truth = rec.load(d / "truth.json")
    out = {k: frame_targets(views, info, p, cfg["sigma_m"]) for k, p in GRIDS.items()}
    K, T = camera_arrays(views)
    g = truth.grasps[0]
    closing = np.asarray(g.closing, float)
    named = {
        "point": np.asarray(g.point, np.float32),
        "closing6": sym6(closing / np.linalg.norm(closing)).astype(np.float32),
        "approach": np.asarray(g.approach, np.float32),
        "visible": np.float32(out["dense"]["named"].max() > 0.3),
    }
    fr = info["frame"]
    meta = {
        "sample": d.parent.name,
        "frame": d.name,
        "dir": str(d),
        "task": fr["task"],
        "kind": fr["kind"],
        "lang": fr["lang"],
        "layout_id": fr.get("layout_id", -1),  # S4-1 category frames do not record it (AFFO-66)
        "frame_rule": fr["frame_rule"],
        "gripper_dist_m": fr.get("gripper_dist_m", float("nan")),  # same
        "n_targets": fr["n_targets"],
        "model": truth.part.model,
        **tags(truth, splits),
    }
    return meta, out, K, T, named


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0, help="only the first N samples (a trial)")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    splits = yaml.safe_load((REPO / cfg["splits_config"]).read_text())
    out = work / cfg["out"] / "cache"
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(p.name for p in (work / cfg["labels"] / "samples").iterdir())
    names = names[: args.limit] if args.limit else names
    jobs = [
        (work / cfg["labels"] / "samples" / n / f, cfg, splits)
        for n in names
        for f in cfg["frames"]
        if (work / cfg["labels"] / "samples" / n / f / "targets.json").exists()
    ]
    with mp.get_context("fork").Pool(args.workers) as pool:
        results = pool.map(one_frame, jobs, chunksize=8)
    metas = [r[0] for r in results]
    langs = sorted({m["lang"] for m in metas})
    for m in metas:
        m["text"] = langs.index(m["lang"])
        m["part"] = part_of(m["sample"], m["split"], cfg["seen_parts"])
    for grid in GRIDS:
        layers = {
            k: np.stack([r[1][grid][k] for r in results]).astype(DTYPES.get(k, np.float16)) for k in results[0][1][grid]
        }
        np.savez(out / f"labels_{grid}.npz", **layers)
    np.savez(out / "cameras.npz", K=np.stack([r[2] for r in results]), T=np.stack([r[3] for r in results]))
    np.savez(out / "named.npz", **{k: np.stack([r[4][k] for r in results]) for k in results[0][4]})
    (out / "frames.json").write_text(json.dumps(metas))
    (out / "langs.json").write_text(json.dumps(langs))
    (work / cfg["out"] / "cache_config.json").write_text(
        json.dumps(resolved(cfg, args.config, args.set, REPO), indent=2)
    )
    from collections import Counter

    print(len(metas), "frames;", len(langs), "instructions")
    print(Counter((m["frame"], m["split"], m["part"]) for m in metas))
    print(
        "far30 frames that fell back to step 0:", sum(m["frame"] == "far30" and m["frame_rule"] != "far" for m in metas)
    )


if __name__ == "__main__":
    main()
