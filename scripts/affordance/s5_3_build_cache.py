"""S5-3 step 2 (CPU): the frame files -> the point-set cache (`affordance_vla/affordance/point_data.py`).

Reads `<out>/demos.json` and `<out>/frames/<sample>/s<step>.npz` (written by `s5_3_render_frames.py`), makes one point
set of `points.n` points per frame (deterministic: seed `points.seed` + frame number) and writes `<out>/cache/`:
frames.json, langs.json and the arrays of `point_data.ARRAYS`.

  python scripts/affordance/s5_3_build_cache.py --config configs/affordance/s5_3_point.yaml [--workers 12]
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from affordance_vla.affordance.point_data import ARRAYS, frame_points
from affordance_vla.config import load_config

REPO = Path(__file__).resolve().parents[2]


def one(args):
    path, cfg, seed = args
    return frame_points(path, cfg, seed)


def frame_list(out: Path, demos: list[dict]) -> list[dict]:
    rows = []
    for d in demos:
        for f in sorted((out / "frames" / d["name"]).glob("s*.npz")):
            step = int(f.stem[1:])
            rows.append(
                {
                    "sample": d["name"],
                    "step": step,
                    "file": str(f.relative_to(out)),
                    "task": d["task"],
                    "label": d["label"],
                    "part": d["part"],
                    "is_main": step == d["main_step"],
                    "event_step": d["event"]["step"],
                }
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config(REPO / args.config)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    out = work / cfg["out"]
    demos = json.loads((out / "demos.json").read_text())
    # written by s5_3_check_split.py: demos with the same kitchen + instance as a benchmark scene
    excluded = out / "check/excluded_demos.json"
    if excluded.exists():
        drop = set(json.loads(excluded.read_text()))
        demos = [d for d in demos if d["name"] not in drop]
        print("excluded demonstrations:", len(drop))
    rows = frame_list(out, demos)[: args.limit or None]
    langs = []
    for r in rows:
        info = json.loads(str(np.load(out / r["file"])["info"]))
        r["lang"] = info["lang"]
        if r["lang"] not in langs:
            langs.append(r["lang"])
        r["text"] = langs.index(r["lang"])
    cache = out / "cache"
    cache.mkdir(exist_ok=True)
    n, p = len(rows), cfg["points"]["n"]
    shapes = {
        "xyz": (n, p, 3),
        "rgb": (n, p, 3),
        "normal": (n, p, 3),
        "cell": (n, p),
        "pad": (n, p),
        "score": (n, p),
        "dir6": (n, p, 6),
        "appr": (n, p, 3),
        "inst": (n, p),
    }
    arrays = {k: np.lib.format.open_memmap(cache / f"{k}.npy", "w+", ARRAYS[k], shapes[k]) for k in ARRAYS}
    jobs = [(out / r["file"], cfg["points"], cfg["points"]["seed"] + i) for i, r in enumerate(rows)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for i, d in enumerate(pool.imap(one, jobs, chunksize=8)):
            rows[i]["voxel_m"] = d["voxel_m"]
            rows[i]["pad_points"] = int(d["pad"].sum())
            for k in ARRAYS:
                arrays[k][i] = d[k]
            if i % 500 == 0:
                print(i, "/", n, flush=True)
    for a in arrays.values():
        a.flush()
    (cache / "frames.json").write_text(json.dumps(rows))
    (cache / "langs.json").write_text(json.dumps(langs))
    print(n, "frames,", len(langs), "instructions")


if __name__ == "__main__":
    main()
