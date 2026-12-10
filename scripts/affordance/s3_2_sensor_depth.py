"""S3-2 step 1 (CPU): the sensor's visible depth per cell of every cached S2-1 frame, from the depth images alone.

Reads `<cache>/frames.json` of the S2-1 cache (read only) and each frame's `view_<camera>.npz` depth image; writes
`<out>/sensor_depth_<grid>.npy` (N, 2, g, g) float32 (`affordance_vla/affordance/heads/sensor.py`: no instance ids,
median of the cell's pixels with geometry). The residual-depth head trains on it and the closed loop decodes with it.

  source envs/server/project_env.sh; python scripts/affordance/s3_2_sensor_depth.py --config \
      configs/affordance/s3_2_heads.yaml
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from affordance_vla.affordance.heads.data import GRID_PATCH
from affordance_vla.affordance.heads.sensor import sensor_depth_cells
from affordance_vla.config import load_config

REPO = Path(__file__).resolve().parents[2]


def one(args: tuple[str, list[str], int]) -> np.ndarray:
    frame_dir, cameras, patch = args
    return np.stack(
        [
            sensor_depth_cells(np.load(Path(frame_dir) / f"view_{c}.npz")["depth"].astype(np.float32), patch)
            for c in cameras
        ]
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    cache = work / cfg["cache"]
    out = work / cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    frames = json.loads((cache / "frames.json").read_text())
    for grid in ("dense",):
        patch = GRID_PATCH[grid]
        with mp.get_context("fork").Pool(args.workers) as pool:
            res = pool.map(one, [(f["dir"], cfg["cameras"], patch) for f in frames], chunksize=32)
        arr = np.stack(res)
        np.save(out / f"sensor_depth_{grid}.npy", arr)
        print(grid, arr.shape, "cells with depth:", float((arr > 0).mean()), flush=True)


if __name__ == "__main__":
    main()
