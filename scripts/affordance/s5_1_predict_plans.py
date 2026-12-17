"""K-Pred, step 2 (GPU, through the queue): the learned map of every episode start -> its record, and the dense map saved (AFFO-66).

As `s3_2_predict_plans.py` (same code path: frozen Qwen3-VL features -> residual dense head -> decoder -> the instruction's
choice), for the frames of `s5_1_render_frames.py` (`<run>/frames/<cell>_<seed>.npz`) and the head of `configs/affordance/s5_1_heads.yaml`.
Writes `<run>/plans/<cell>_<seed>.json` (what the closed-loop client reads: `CategoryPredictedFeed`) and, new here, the raw dense output
of the head for every episode (`<run>/maps/<cell>_<seed>.npz`: score, direction, approach, contact depth, offset, confidence,
selection per cell and view; AFFO-66 asks for the map at every read, R0 had to recompute it). The head is the seed with the lowest
validation loss in the head's `train_record.json` (chosen before any closed-loop number existed).

  bash scripts/server/submit_queue_job.sh 164 s5_1_predict 16000 1 "cards=1 2 3" -- bash $PWD/scripts/affordance/run_s5_1_predict_gpu.sh
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import s3_2_predict_plans as s32
import torch
from r0_recompute_maps import recompute

from affordance_vla.affordance.heads.online import OnlineMap, text_stats_of
from affordance_vla.config import git_commit, load_config
from affordance_vla.training.afford_qwen_features import QwenFeatures

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/affordance/s5_1_heads.yaml")
    ap.add_argument("--run", default="runs/rc365_category/s5_1_v1/kpred")
    ap.add_argument("--seed", type=int, help="the head's training seed (default: lowest validation loss)")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    heads, cache = work / cfg["out"], work / cfg["cache"]
    seed = args.seed if args.seed is not None else s32.best_seed(json.loads((heads / "train_record.json").read_text()))
    fx = QwenFeatures(str(work / cfg["vlm"]), "cuda")
    langs = json.loads((cache / "langs.json").read_text())
    om = OnlineMap(fx, torch.load(heads / "heads" / f"dense_s{seed}.pt", map_location="cuda"), text_stats_of(fx, langs))
    diff = float(np.abs(om.text(langs[0]) - np.load(cache / "text.npy")[0]).max())
    head_info = {"config": args.config, "seed": seed, "checkpoint": str((heads / "heads" / f"dense_s{seed}.pt").relative_to(work)),
                 "commit": git_commit(REPO), "text_standardisation_max_diff": diff, "residual_depth": True}
    print("head seed", seed, "text check max diff", diff, flush=True)
    out = work / args.run
    (out / "plans").mkdir(parents=True, exist_ok=True)
    (out / "maps").mkdir(parents=True, exist_ok=True)
    for npz in sorted((out / "frames").glob("*.npz")):
        target = out / "plans" / (npz.stem + ".json")
        if target.exists():
            continue
        target.write_text(json.dumps(s32.plan_file(om, npz, head_info)))
        z = np.load(npz, allow_pickle=False)
        res = recompute(om, z)
        np.savez_compressed(out / "maps" / (npz.stem + ".npz"), depth_cells=res["depth_cells"], **res["raw"])
        print(npz.stem, flush=True)


if __name__ == "__main__":
    main()
