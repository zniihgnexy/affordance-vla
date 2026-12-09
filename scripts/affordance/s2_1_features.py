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


def ordering_check(dense: np.ndarray) -> dict:
    """Are the patch features in raster order? Neighbouring patches must be more alike than distant ones (cosine of the
    mean-removed features, 40 frames): a wrong token order would make the two equal."""
    x = np.asarray(dense[: min(len(dense), 200 * 5) : 5], np.float32).reshape(-1, GRID, GRID, dense.shape[-1])
    x = x - x.mean((0, 1, 2))
    x /= np.linalg.norm(x, axis=-1, keepdims=True)

    def sim(dr: int, dc: int) -> float:
        return float((x[:, : GRID - dr, : GRID - dc] * x[:, dr:, dc:]).sum(-1).mean())

    out = {
        "right_neighbour": sim(0, 1),
        "below_neighbour": sim(1, 0),
        "3_apart": sim(0, 3),
        "6_apart": sim(6, 6),
        "10_apart": sim(0, 10),
    }
    out["ok"] = bool(
        out["right_neighbour"] > out["3_apart"] > out["10_apart"] and out["below_neighbour"] > out["6_apart"]
    )
    return out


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
    record["ordering_check"] = ordering_check(dense)
    langs = json.loads((cache / "langs.json").read_text())
    text = fx.instructions(langs)
    text = (text - text.mean(0)) / (text.std(0) + 1e-6)
    np.save(cache / "text.npy", text.astype(np.float32))
    record |= {"seconds": time.time() - began, "instructions": len(langs)}
    (cache / "features_record.json").write_text(json.dumps(record, indent=2))
    print("done", record["seconds"], "s", flush=True)


if __name__ == "__main__":
    main()
