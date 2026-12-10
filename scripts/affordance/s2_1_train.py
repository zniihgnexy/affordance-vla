"""S2-1 step 4 (GPU, through the queue): train the three heads on the cached features and write their outputs for
every frame.

For each head and seed: train on the `train` part of the main frame (`far30`), keep the epoch with the lowest loss on
the
`val` part, save `<out>/heads/<head>_s<seed>.pt` (+ history) and `<out>/preds/<head>_s<seed>.npz` (raw outputs of all
frames: also the far15 and lead30 frames, which are only ever tested on). `train_record.json`: seeds, commit, seconds.

  bash scripts/server/submit_queue_job.sh 164 s2_1_train 20000 1 "cards=0 1 2" -- \
      bash $PWD/scripts/affordance/run_s2_1_train_gpu.sh
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from affordance_vla.affordance.heads.data import HeadData
from affordance_vla.affordance.heads.train import fit, predict_all
from affordance_vla.config import git_commit, load_config

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--heads", nargs="*", default=None)
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    root = work / cfg["out"]
    (root / "heads").mkdir(exist_ok=True)
    (root / "preds").mkdir(exist_ok=True)
    began, record = time.time(), {"commit": git_commit(REPO), "seeds": cfg["seeds"], "runs": []}
    for head in args.heads or cfg["heads"]:
        cache = work / cfg["cache"] if cfg.get("cache") else root / "cache"  # AFFO-60: another run's cache, read only
        sdepth = root / f"sensor_depth_{head}.npy" if cfg.get("sensor_depth") and head != "regression" else None
        data = HeadData(cache, head, sdepth)
        tr = data.select(frame=cfg["main_frame"], part="train")
        va = data.select(frame=cfg["main_frame"], part="val")
        print(f"{head}: {len(tr)} train, {len(va)} val frames; features {data.feats.shape}", flush=True)
        for seed in cfg["seeds"]:
            t0 = time.time()
            model, history = fit(head, data, tr, va, cfg["train"], seed, "cuda")
            torch.save(model.state_dict(), root / "heads" / f"{head}_s{seed}.pt")
            (root / "heads" / f"{head}_s{seed}_history.json").write_text(json.dumps(history))
            np.savez(root / "preds" / f"{head}_s{seed}.npz", **predict_all(model, head, data, "cuda"))
            best = min((r for r in history if "epoch" in r), key=lambda r: r["val"])
            record["runs"].append(
                {
                    "head": head,
                    "seed": seed,
                    "train_frames": len(tr),
                    "val_frames": len(va),
                    "best_epoch": best["epoch"],
                    "best_val": best["val"],
                    "params": sum(p.numel() for p in model.parameters()),
                    "seconds": time.time() - t0,
                }
            )
            print(record["runs"][-1], flush=True)
    record["seconds_total"] = time.time() - began
    (root / "train_record.json").write_text(json.dumps(record, indent=2))
    print("done", record["seconds_total"], "s", flush=True)


if __name__ == "__main__":
    main()
