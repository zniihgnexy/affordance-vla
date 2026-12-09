"""R0 review, step 1: recompute the dense map of every S3-2 episode start and check it against `plans/`.

The frames of `s3_2_end_to_end_v1/frames/` go through the deployed path of S3-2 (frozen Qwen3-VL features -> residual
dense head `dense_s2.pt` -> the module's decoder -> the instruction's choice), the same code as
`scripts/affordance/s3_2_predict_plans.py` (`OnlineMap`). What the GPU run did not keep is saved here: the raw dense
output of every episode (score, direction, approach, contact depth, offset, confidence, selection per cell and view).
The candidates decoded again are compared with `plans/<task>_<seed>.json` (`compare.json`: millimetres).

CPU (the default; AFFO-65 measured it: 2.8 s per episode, 7.5 min for the text statistics, but the result differs
from the GPU run by more than 1 mm, see the record) and GPU (`--device cuda`, only through the queue:
`scripts/affordance/run_r0_recompute_gpu.sh`, the same device and dtype as the run that wrote `plans/`).

  source envs/server/project_env.sh
  PYTHONPATH=$PWD python scripts/affordance/r0_recompute_maps.py --threads 8 [--limit 2] [--dtype bf16|fp32]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from affordance_vla.affordance.heads.data import GRID_PATCH
from affordance_vla.affordance.heads.online import HEAD, OnlineMap, text_stats_of
from affordance_vla.affordance.heads.predict import decode_head_frame
from affordance_vla.affordance.heads.sensor import sensor_depth_cells
from affordance_vla.affordance.schema import Camera
from affordance_vla.config import load_config
from affordance_vla.training.afford_qwen_features import QwenFeatures

REPO = Path(__file__).resolve().parents[2]
CAMS = ("robot0_agentview_left", "robot0_agentview_right")
RAW_KEYS = ("score", "dir", "appr", "cdepth", "offset", "conf", "sel")
DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}


def recompute(om: OnlineMap, z) -> dict:
    """The raw dense output of one frame and the candidates decoded from it (the decoder of `OnlineMap.predict`)."""
    patch = GRID_PATCH[HEAD]
    cams = [Camera(CAMS[v], z["K"][v], z["T"][v], (224, 224)) for v in range(2)]
    cells = np.stack([sensor_depth_cells(d, patch) for d in z["depth"]])
    out = om.raw_output(z["rgb"], cells, str(z["lang"]))
    cands, sel, _ = decode_head_frame(HEAD, out, cams, patch, cells)
    return {"raw": out, "depth_cells": cells, "cands": cands, "sel": np.asarray(sel, float)}


def compare(res: dict, plan: dict) -> dict:
    """Candidates and the chosen contact against the saved plan (frame S2-1, metres)."""
    ref = np.array([c["point_s21"] for c in plan["candidates"]]).reshape(-1, 3)
    pts = np.array([c.point for c in res["cands"]]).reshape(-1, 3)
    chosen = int(np.argmax(res["sel"])) if len(pts) else None
    same_n = len(pts) == len(ref)
    d = np.linalg.norm(pts - ref, axis=1) if same_n and len(pts) else np.array([np.inf])
    cd = (
        float(
            np.abs(np.array([c.confidence for c in res["cands"]]) - [c["confidence"] for c in plan["candidates"]]).max()
        )
        if same_n and len(pts)
        else None
    )
    return {
        "n_candidates": len(pts),
        "n_saved": len(ref),
        "same_count": same_n,
        "chosen": chosen,
        "chosen_saved": plan["chosen"],
        "same_chosen": chosen == plan["chosen"],
        "max_point_diff_mm": float(d.max() * 1000),
        "chosen_point_diff_mm": float(np.linalg.norm(pts[chosen] - ref[plan["chosen"]]) * 1000)
        if same_n and chosen is not None
        else None,
        "max_conf_diff": cd,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/affordance/s3_2_heads.yaml")
    ap.add_argument("--run", default="runs/affordance_module/s3_2_end_to_end_v1")
    ap.add_argument("--out", default="runs/affordance_module/s3_v_review_v1/maps")
    ap.add_argument("--dtype", choices=list(DTYPES), default="bf16")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument(
        "--text",
        nargs="+",
        choices=["cache", "model"],
        default=["cache", "model"],
        help="cache: the S2-1 cache's standardised embedding where the instruction is in it (the GPU's own "
        "numbers), the model for the others; model: the loaded model for every instruction",
    )
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--limit", type=int, help="only the first N episodes")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cfg = load_config(REPO / args.config)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    cache = work / cfg["cache"]
    langs = json.loads((cache / "langs.json").read_text())
    t0 = time.time()
    fx = QwenFeatures(str(work / cfg["vlm"]), args.device, DTYPES[args.dtype])
    stats_file = (
        work / args.out / f"text_stats_{args.device}_{args.dtype}.npz"
    )  # 373 instructions through the language model: keep it
    if stats_file.exists():
        stats = tuple(np.load(stats_file)[k] for k in ("mean", "std"))
    else:
        stats = text_stats_of(fx, langs)
        stats_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(stats_file, mean=stats[0], std=stats[1])
    print("text statistics ready after", round(time.time() - t0, 1), "s", flush=True)
    om = OnlineMap(
        fx, torch.load(work / cfg["out"] / "heads" / "dense_s2.pt", map_location=args.device), stats, args.device
    )
    print(
        "loaded in",
        round(time.time() - t0, 1),
        "s; text check",
        float(np.abs(om.text(langs[0]) - np.load(cache / "text.npy")[0]).max()),
        flush=True,
    )
    cached = dict(zip(langs, np.load(cache / "text.npy")))
    model_text = om.text
    for mode in args.text:
        om.text = (lambda lang: cached[lang] if lang in cached else model_text(lang)) if mode == "cache" else model_text
        out = work / args.out / f"{args.device}_{args.dtype}_text_{mode}"
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        for npz in sorted((work / args.run / "frames").glob("*.npz"))[: args.limit]:
            t1 = time.time()
            z = np.load(npz, allow_pickle=False)
            res = recompute(om, z)
            plan = json.loads((work / args.run / "plans" / f"{npz.stem}.json").read_text())
            row = {
                "id": npz.stem,
                "text": mode,
                "text_from_cache": str(z["lang"]) in cached,
                "seconds": round(time.time() - t1, 1),
            } | compare(res, plan)
            np.savez_compressed(
                out / f"{npz.stem}.npz",
                **{k: res["raw"][k].astype(np.float32) for k in RAW_KEYS},
                depth_cells=res["depth_cells"],
            )
            rows.append(row)
            print(json.dumps(row), flush=True)
        (out / "compare.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
