"""S5 offline benchmark, reference (i): the S3-2 residual-depth dense head on the benchmark frames (GPU, queue).

Same deployed path as `s3_2_predict_plans.py` (`heads/online.py`: frozen Qwen3-VL features -> head -> decoder ->
the instruction's choice) and the same head (the seed with the lowest validation loss in S3-2's `train_record.json`).
Input: `s5_bench.load_inputs` only (two views, depth, K, T, instruction). One prediction file per frame
(`<out>/<cell>_<index>.json`, layout of `s5_bench.py`), plus `run_config.json` with the head and the time spent.

  bash scripts/server/submit_queue_job.sh 164 s5_2_s32_head 16000 1 "cards=2 3 5 6 7" -- \
      bash $PWD/scripts/affordance/run_s5_bench_s32_head_gpu.sh --root $W/runs/rc365_category/s5_bench_v1 \
      --out $W/runs/rc365_category/s5_2_reg_v1/preds/s32
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from affordance_vla.affordance import s5_bench as bench
from affordance_vla.affordance.heads.online import OnlineMap, text_stats_of
from affordance_vla.affordance.schema import Camera
from affordance_vla.config import git_commit, load_config
from affordance_vla.training.afford_qwen_features import QwenFeatures

REPO = Path(__file__).resolve().parents[2]
CAMS = ("robot0_agentview_left", "robot0_agentview_right")


def best_seed(train_record: dict) -> int:
    """The head seed with the lowest validation loss (chosen before any benchmark number existed; as S3-2's step 2)."""
    runs = [r for r in train_record["runs"] if r["head"] == "dense"]
    return int(min(runs, key=lambda r: r["best_val"])["seed"])


def predict_frame(om: OnlineMap, path: Path, head_info: dict) -> dict:
    f = bench.load_inputs(path)
    cams = [Camera(CAMS[v], f["K"][v], f["T"][v], (224, 224)) for v in range(2)]
    meta = {"frame": path.stem, "head": head_info}
    res = om.predict(f["rgb"], f["depth"], f["lang"], cams, meta)
    if res.record is None:
        return {"record": None, "status": "no_record", "info": {"n_candidates": 0}}
    info = {
        "n_candidates": len(res.candidates),
        "chosen": res.chosen,
        "candidates": [
            {"point": c.point.tolist(), "confidence": float(c.confidence), "selection": float(res.selection[k])}
            for k, c in enumerate(res.candidates)
        ],
    }
    return {"record": res.record.to_dict(), "status": "ok", "info": info}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--config", default="configs/affordance/s3_2_heads.yaml")
    ap.add_argument("--seed", type=int)
    args = ap.parse_args()
    cfg = load_config(REPO / args.config)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    heads = work / cfg["out"]
    seed = args.seed if args.seed is not None else best_seed(json.loads((heads / "train_record.json").read_text()))
    cache = work / cfg["cache"]
    t0 = time.time()
    fx = QwenFeatures(str(work / cfg["vlm"]), "cuda")
    langs = json.loads((cache / "langs.json").read_text())
    om = OnlineMap(fx, torch.load(heads / "heads" / f"dense_s{seed}.pt", map_location="cuda"), text_stats_of(fx, langs))
    diff = float(np.abs(om.text(langs[0]) - np.load(cache / "text.npy")[0]).max())
    head_info = {"config": args.config, "seed": seed, "text_standardisation_max_diff": diff, "residual_depth": True}
    print("head seed", seed, "text check max diff", diff, flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.root)
    n = 0
    for path in sorted((root / args.frames).glob("*.npz")):
        target = out / f"{path.stem}.json"
        if not target.exists():
            target.write_text(json.dumps(predict_frame(om, path, head_info)))
            n += 1
    run = {"head": head_info, "commit": git_commit(REPO), "frames_written": n, "seconds": round(time.time() - t0, 1)}
    (out / "run_config.json").write_text(json.dumps(run, indent=1))
    print("done", run, flush=True)


if __name__ == "__main__":
    main()
