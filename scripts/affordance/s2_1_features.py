"""S2-1 step 3 (GPU, through the queue): frozen Qwen3-VL features of every cached frame, and the instruction embeddings.

Writes `<out>/cache/feat_dense.npy` (N, 2, 256, 1024) and `feat_grid.npy` (N, 2, 64, 2560) float16, `text.npy`
(distinct instructions, standardised), `features_record.json` (weights used, the check that AFFO-16's vision
tower equals
the base model's, a position check of the token order, the time). Nothing is trained.

  bash scripts/server/submit_queue_job.sh 164 s2_1_features 30000 1 "cards=0 1 2" -- \
      bash $PWD/scripts/affordance/run_s2_1_features_gpu.sh
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from affordance_vla.config import load_config
from affordance_vla.training.afford_qwen_features import GRID, QwenFeatures

REPO = Path(__file__).resolve().parents[2]
AFFO16 = "runs/robocasa365_starvla/affo16_base_oft_lora_merged_48000/checkpoints/steps_48000_pytorch_model.pt"


def vision_tower_matches(work: Path, base_dir: Path) -> dict:
    """Are all vision-tower weights of AFFO-16's checkpoint equal to the base model's? (the LoRA is on the language
    layers)"""
    from safetensors import safe_open

    sd = torch.load(work / AFFO16, map_location="cpu", weights_only=True, mmap=True)
    index = json.loads((base_dir / "model.safetensors.index.json").read_text())["weight_map"]
    keys = [k for k in sd if ".visual." in k]
    worst = 0.0
    for k in keys:
        name = "model.visual." + k.split(".visual.", 1)[1]
        with safe_open(str(base_dir / index[name]), "pt") as f:
            worst = max(worst, float((f.get_tensor(name).float() - sd[k].float()).abs().max()))
    return {"tensors": len(keys), "max_abs_difference": worst}


def position_check(fx: QwenFeatures) -> dict:
    """A grey image with a white square over patch rows 2-4, columns 10-12: the patch features must change there."""
    img = np.full((224, 224, 3), 120, np.uint8)
    base, _ = fx.images([img])
    img[2 * 14 : 5 * 14, 10 * 14 : 13 * 14] = 255
    patch, _ = fx.images([img])
    delta = (patch.float() - base.float()).norm(dim=-1)[0].reshape(GRID, GRID).numpy()
    r, c = np.unravel_index(int(delta.argmax()), delta.shape)
    inside = delta[1:6, 9:14].sum() / delta.sum()  # the square and a one-cell margin
    return {
        "square_rows": [2, 4],
        "square_cols": [10, 12],
        "largest_change_at": [int(r), int(c)],
        "share_of_change_in_square_plus_margin": float(inside),
        "ok": bool(1 <= r <= 5 and 9 <= c <= 13 and inside > 0.5),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    cache = work / cfg["out"] / "cache"
    frames = json.loads((cache / "frames.json").read_text())
    n = args.limit or len(frames)
    began = time.time()
    fx = QwenFeatures(str(work / cfg["vlm"]), "cuda")
    record = {
        "vlm": cfg["vlm"],
        "vision_tower_vs_affo16": vision_tower_matches(work, work / cfg["vlm"]),
        "position_check": position_check(fx),
        "frames": n,
    }
    print(record, flush=True)
    dense = np.lib.format.open_memmap(cache / "feat_dense.npy", "w+", np.float16, (n, 2, GRID * GRID, 1024))
    grid = np.lib.format.open_memmap(cache / "feat_grid.npy", "w+", np.float16, (n, 2, (GRID // 2) ** 2, 2560))
    bs = cfg["features"]["batch_images"] // 2
    for k in range(0, n, bs):
        part = frames[k : min(n, k + bs)]
        imgs = [
            np.asarray(Image.open(Path(f["dir"]) / f"rgb_{c}.png").convert("RGB")) for f in part for c in cfg["cameras"]
        ]
        patch, merged = fx.images(imgs)
        dense[k : k + len(part)] = patch.reshape(len(part), 2, GRID * GRID, -1).numpy()
        grid[k : k + len(part)] = merged.reshape(len(part), 2, (GRID // 2) ** 2, -1).numpy()
        if (k // bs) % 20 == 0:
            print(f"{k + len(part)}/{n} frames {time.time() - began:.0f}s", flush=True)
    dense.flush(), grid.flush()
    langs = json.loads((cache / "langs.json").read_text())
    text = fx.instructions(langs)
    text = (text - text.mean(0)) / (text.std(0) + 1e-6)
    np.save(cache / "text.npy", text.astype(np.float32))
    record |= {"seconds": time.time() - began, "instructions": len(langs)}
    (cache / "features_record.json").write_text(json.dumps(record, indent=2))
    print("done", record["seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
