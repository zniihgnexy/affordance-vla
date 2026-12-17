"""S5-3 step 5 (GPU, queue): a trained point head on the frames of the S5 offline benchmark -> prediction files.

Per frame: `s5_bench.load_inputs` (images, depth, cameras, instruction, base pose: no truth, no segmentation, no
instance
name) -> point set -> frozen Qwen3-VL features -> head -> decode (`point_decode.py`) ->
`<out>/preds/<name>/<cell>_<i>.json`
= {"record": interaction_record/v1 or null, "status"} (the format `s5_bench_score.py` reads). Also the raw per-point
outputs
`<out>/outputs/<name>/<cell>_<i>.npz` (for the figures). `--frames frames_dev` runs the development frames instead.

  bash scripts/server/submit_queue_job.sh 164 s5_3_predict 16000 1 "cards=0 1 2 3 5 6 7" \
      -- bash $PWD/scripts/affordance/run_s5_3_gpu.sh predict --variant main
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from affordance_vla.affordance import point_cloud as pc
from affordance_vla.affordance import s5_bench as bench
from affordance_vla.affordance.heads.online import text_stats_of
from affordance_vla.affordance.point_data import CENTRE, SCALE
from affordance_vla.affordance.point_decode import decode_frame, frame_record
from affordance_vla.affordance.point_train import build_model
from affordance_vla.config import git_commit, load_config
from affordance_vla.training.afford_qwen_features import QwenFeatures

REPO = Path(__file__).resolve().parents[2]


def predict_frame(model, fx, stats, inputs: dict, cfg: dict, vlm: bool) -> dict:
    """Raw per-point outputs and the point set of one frame (`inputs` = `bench.load_inputs`)."""
    ps = pc.sample_points(inputs, cfg["points"], cfg["points"]["seed"])
    xyz = torch.from_numpy((ps["xyz"] - CENTRE) / SCALE)[None].cuda()
    attr = torch.from_numpy(np.concatenate([ps["rgb"] / 255.0 - 0.5, ps["normal"]], axis=1).astype(np.float32))[
        None
    ].cuda()
    text = torch.from_numpy(((fx.instructions([inputs["lang"]])[0] - stats[0]) / (stats[1] + 1e-6)).astype(np.float32))[
        None
    ].cuda()
    feats = None
    if vlm:
        patch, _ = fx.images([inputs["rgb"][0], inputs["rgb"][1]])
        flat = patch.float().reshape(-1, patch.shape[-1])
        feats = flat[torch.from_numpy(ps["cell"].astype(np.int64))][None].cuda()
    with torch.no_grad():
        out = model(xyz, attr, feats, text)
    return {"points": ps, "out": {k: v[0].float().cpu().numpy() for k, v in out.items()}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/affordance/s5_3_point.yaml")
    ap.add_argument("--variant", default="main")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frames", default="frames", choices=("frames", "frames_dev"))
    ap.add_argument("--cells", nargs="*", default=["M_seen", "M_tall_thin", "D_seen"])
    ap.add_argument("--name", help="method name (default: pointmap_<variant>[_dev])")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config(REPO / args.config)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    out = work / cfg["out"]
    name = args.name or f"pointmap_{args.variant}" + ("_dev" if args.frames == "frames_dev" else "")
    vlm = cfg["variants"][args.variant]["vlm_features"]
    model = build_model(cfg, 2560, vlm, cfg["features"]["dim"]).cuda()
    model.load_state_dict(torch.load(out / "heads" / f"{args.variant}_s{args.seed}.pt", map_location="cuda"))
    model.eval()
    fx = QwenFeatures(str(work / cfg["vlm"]), "cuda")
    stats = text_stats_of(fx, json.loads((work / cfg["cache_s2_1"] / "langs.json").read_text()))
    (out / "preds" / name).mkdir(parents=True, exist_ok=True)
    (out / "outputs" / name).mkdir(parents=True, exist_ok=True)
    root = work / cfg["bench"]
    commit = git_commit(REPO)
    for cell in args.cells:
        files = [p for p in sorted((root / args.frames).glob(f"{cell}_*.npz"))][: args.limit or None]
        for path in files:
            inputs = bench.load_inputs(path)
            r = predict_frame(model, fx, stats, inputs, cfg, vlm)
            ps = r["points"]
            cands, sel, log = decode_frame(r["out"], ps["xyz"], ps["pad"], cfg["decode"])
            meta = {
                "method": name,
                "variant": args.variant,
                "seed": args.seed,
                "frame": path.stem,
                "commit": commit,
                "frame_tag": "base",
            }
            record = frame_record(cands, sel, log, meta)
            (out / "preds" / name / f"{path.stem}.json").write_text(
                json.dumps(
                    {"record": None if record is None else record.to_dict(), "status": "ok" if record else "no_target"}
                )
            )
            np.savez_compressed(
                out / "outputs" / name / f"{path.stem}.npz",
                xyz=ps["xyz"],
                pad=ps["pad"],
                pix=ps["pix"],
                view=ps["view"],
                **{k: v.astype(np.float16) for k, v in r["out"].items()},
            )
            print(path.stem, len(cands), flush=True)


if __name__ == "__main__":
    main()
