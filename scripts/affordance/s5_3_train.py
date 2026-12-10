"""S5-3 step 4 (GPU, queue): train the point head variants of the config on the cache.

`variants.<name>`: `frames` (`all`: every frame of the training demonstrations; `main_only`: one frame per
demonstration, the S2-1 /
S4-1 main frame: the "654 frames" ablation) and `vlm_features`. Writes `<out>/heads/<variant>_s<seed>.pt` and
`_history.json`,
and appends the run to `<out>/train_record.json` (config, seed, frame counts, parameters, GPU seconds).

  bash scripts/server/submit_queue_job.sh 164 s5_3_train 16000 1 "cards=0 1 2 3 5 6 7" \
      -- bash $PWD/scripts/affordance/run_s5_3_gpu.sh train --variants main
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from affordance_vla.affordance.point_data import PointData
from affordance_vla.affordance.point_head import count_parameters
from affordance_vla.affordance.point_train import fit
from affordance_vla.config import git_commit, load_config

REPO = Path(__file__).resolve().parents[2]


def split_indices(data: PointData, frames: str) -> tuple[np.ndarray, np.ndarray]:
    extra = {"is_main": True} if frames == "main_only" else {}
    return data.select(part="train", **extra), data.select(part="val", **extra)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/affordance/s5_3_point.yaml")
    ap.add_argument("--variants", nargs="+", default=["main"])
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    out = work / cfg["out"]
    (out / "heads").mkdir(exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    record_path = out / "train_record.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {"runs": []}
    for name in args.variants:
        v = cfg["variants"][name]
        cfg_v = {**cfg, "train": {**cfg["train"], "epochs": v.get("epochs", cfg["train"]["epochs"])}}
        data = PointData(out / "cache", with_feats=v["vlm_features"])
        train, val = split_indices(data, v["frames"])
        for seed in cfg["train"]["seeds"]:
            target = out / "heads" / f"{name}_s{seed}.pt"
            if target.exists():
                print("exists, skipped:", target)
                continue
            began = time.time()
            model, history = fit(
                data, train, val, cfg_v, v["vlm_features"], seed, "cuda", log=lambda s: print(name, seed, s, flush=True)
            )
            torch.save(model.state_dict(), target)
            (out / "heads" / f"{name}_s{seed}_history.json").write_text(json.dumps(history))
            record["runs"].append(
                {
                    "variant": name,
                    "seed": seed,
                    **v,
                    "epochs": cfg_v["train"]["epochs"],
                    "train_frames": int(len(train)),
                    "val_frames": int(len(val)),
                    "train_demos": len({data.frames[i]["sample"] for i in train}),
                    "parameters": count_parameters(model),
                    "checkpoint": str(target.relative_to(work)),
                    "best_val": min(h["val"] for h in history),
                    "gpu_seconds": time.time() - began,
                    "commit": git_commit(REPO),
                    "config": args.config,
                    "overrides": args.set,
                }
            )
            record_path.write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
