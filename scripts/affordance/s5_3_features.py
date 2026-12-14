"""S5-3 step 3 (GPU, queue): frozen Qwen3-VL patch features of every cached frame and the instruction embeddings.

Same extractor and 224 px frames as S2-1; the instructions are standardised with the statistics of S2-1's 373
instructions (as `OnlineMap` does), so a head reads the same numbers a deployed one would. Writes
`<out>/cache/feats.npy` (N, 2, 256, 1024) float16 and `text.npy`; `features_record.json`.

  bash scripts/server/submit_queue_job.sh 164 s5_3_features 16000 1 "cards=0 1 2 3 5 6 7" \
      -- bash $PWD/scripts/affordance/run_s5_3_gpu.sh features
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from affordance_vla.affordance.heads.online import text_stats_of
from affordance_vla.config import load_config
from affordance_vla.training.afford_qwen_features import GRID, QwenFeatures

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/affordance/s5_3_point.yaml")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config(REPO / args.config)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    out = work / cfg["out"]
    cache = out / "cache"
    frames = json.loads((cache / "frames.json").read_text())
    n = args.limit or len(frames)
    began = time.time()
    fx = QwenFeatures(str(work / cfg["vlm"]), "cuda")
    feats = np.lib.format.open_memmap(cache / "feats.npy", "w+", np.float16, (n, 2, GRID * GRID, 1024))
    for k in range(0, n, 16):
        part = frames[k : min(n, k + 16)]
        imgs = [im for f in part for im in np.load(out / f["file"])["rgb"]]
        patch, _ = fx.images(imgs)
        feats[k : k + len(part)] = patch.reshape(len(part), 2, GRID * GRID, -1).numpy()
        if (k // 16) % 25 == 0:
            print(f"{k + len(part)}/{n} frames {time.time() - began:.0f}s", flush=True)
    feats.flush()
    s21_langs = json.loads((work / cfg["cache_s2_1"] / "langs.json").read_text())
    mean, std = text_stats_of(fx, s21_langs)
    langs = json.loads((cache / "langs.json").read_text())
    text = ((fx.instructions(langs) - mean) / (std + 1e-6)).astype(np.float32)
    np.save(cache / "text.npy", text)
    (cache / "features_record.json").write_text(
        json.dumps(
            {
                "vlm": cfg["vlm"],
                "frames": n,
                "instructions": len(langs),
                "text_stats": "mean/std of S2-1's 373 instructions",
                "seconds": time.time() - began,
            },
            indent=2,
        )
    )
    print("done", time.time() - began, "s")


if __name__ == "__main__":
    main()
