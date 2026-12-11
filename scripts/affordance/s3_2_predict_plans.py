"""S3-2 closed loop, step 2 (GPU, through the queue): the learned map of every episode start -> its record.

Reads the frames of `s3_2_render_frames.py` (`<run>/frames/<task>_<seed>.npz`), runs the deployed path of the
residual-depth dense head (`affordance_vla/affordance/heads/online.py`: frozen Qwen3-VL features -> head -> decoder ->
instruction's choice) with one trained head (the seed with the lowest validation loss in S3-2's `train_record.json`,
chosen before any closed-loop number existed) and writes `<run>/plans/<task>_<seed>.json`: the record with its decode
log, the candidates, the head, the frames' pixel hash and pose, and the oracle's contact for scoring only.
The closed-loop client reads these files (`affordance_vla/sim/rc365_plan_feed_pred.py`).

  bash scripts/server/submit_queue_job.sh 164 s3_2_predict 16000 1 "cards=0 1 2 3 5 6 7" -- \
      bash $PWD/scripts/affordance/run_s3_2_predict_gpu.sh
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from affordance_vla.affordance.heads.online import OnlineMap, text_stats_of
from affordance_vla.affordance.schema import Camera
from affordance_vla.config import git_commit, load_config
from affordance_vla.plan.rc365_map_plan import Framed, map_plan_from_record, s2_1_pose
from affordance_vla.training.afford_qwen_features import QwenFeatures

REPO = Path(__file__).resolve().parents[2]
CAMS = ("robot0_agentview_left", "robot0_agentview_right")


def best_seed(train_record: dict) -> int:
    runs = [r for r in train_record["runs"] if r["head"] == "dense"]
    return int(min(runs, key=lambda r: r["best_val"])["seed"])


def plan_file(om: OnlineMap, npz: Path, head_info: dict) -> dict:
    z = np.load(npz, allow_pickle=False)
    cams = [Camera(CAMS[v], z["K"][v], z["T"][v], (224, 224)) for v in range(2)]
    gt = np.asarray(z["gt_contact_world"], float)
    meta = {"task": str(z["task"]), "seed": int(z["seed"]), "frame": "episode_start", "head": head_info}
    res = om.predict(z["rgb"], z["depth"], str(z["lang"]), cams, meta)
    pose = s2_1_pose(z["s21_R"], z["s21_t"])
    body = {
        "task": str(z["task"]),
        "seed": int(z["seed"]),
        "index": int(z["index"]),
        "lang": str(z["lang"]),
        "frame_sha": str(z["frame_sha"]),
        "head": head_info,
        "n_candidates": len(res.candidates),
        "s21_R": z["s21_R"].tolist(),
        "s21_t": z["s21_t"].tolist(),
        "gt": {"contact_world": gt.tolist(), "contact_q7": z["gt_contact_q7"].tolist(), "kind": str(z["gt_kind"])},
        "candidates": [
            {
                "point_s21": c.point.tolist(),
                "confidence": float(c.confidence),
                "selection": float(res.selection[k]),
                "point_world": pose.to_world(Framed(pose.frame, c.point)).xyz.tolist(),
            }
            for k, c in enumerate(res.candidates)
        ],
        "chosen": res.chosen,
        "record": None if res.record is None else res.record.to_dict(),
    }
    if res.record is not None:
        mp = map_plan_from_record(res.record, pose)
        body["map_plan_world"] = {k: getattr(mp, k).tolist() for k in ("contact", "approach", "closing")}
        body["chosen_to_gt_m"] = float(np.linalg.norm(mp.contact - gt))
        body["nearest_candidate_to_gt_m"] = float(
            min(np.linalg.norm(np.asarray(c["point_world"]) - gt) for c in body["candidates"])
        )
    return body


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/affordance/s3_2_heads.yaml")
    ap.add_argument("--run", default="runs/affordance_module/s3_2_end_to_end_v1")
    ap.add_argument("--seed", type=int, help="the head's training seed (default: lowest validation loss)")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    heads = work / cfg["out"]
    seed = args.seed if args.seed is not None else best_seed(json.loads((heads / "train_record.json").read_text()))
    cache = work / cfg["cache"]
    fx = QwenFeatures(str(work / cfg["vlm"]), "cuda")
    stats = text_stats_of(fx, json.loads((cache / "langs.json").read_text()))
    om = OnlineMap(fx, torch.load(heads / "heads" / f"dense_s{seed}.pt", map_location="cuda"), stats)
    # the cached standardised embedding of an S2-1 instruction must be reproduced (same extractor, same statistics)
    langs = json.loads((cache / "langs.json").read_text())
    cached = np.load(cache / "text.npy")
    diff = float(np.abs(om.text(langs[0]) - cached[0]).max())
    head_info = {
        "config": args.config,
        "seed": seed,
        "checkpoint": str((heads / "heads" / f"dense_s{seed}.pt").relative_to(work)),
        "commit": git_commit(REPO),
        "text_standardisation_max_diff": diff,
        "residual_depth": True,
    }
    print("head seed", seed, "text check max diff", diff, flush=True)
    out = work / args.run / "plans"
    out.mkdir(parents=True, exist_ok=True)
    for npz in sorted((work / args.run / "frames").glob("*.npz")):
        target = out / (npz.stem + ".json")
        if target.exists():
            continue
        target.write_text(json.dumps(plan_file(om, npz, head_info)))
        print(npz.stem, flush=True)


if __name__ == "__main__":
    main()
