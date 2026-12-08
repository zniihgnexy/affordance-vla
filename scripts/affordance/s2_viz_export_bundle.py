"""AFFO-57 (server, CPU): export the small data bundle the stage-2 visualisation notebook reads, so that the notebook
runs on the Mac without the NAS.

Reads S2-1's cache, predictions, evaluation rows and training histories, the S1-1/S2-1 label frames and S1-2's Q7
snapshots (all read only) and writes `<repo>/<bundle>/` (see `configs/affordance/s2_viz.yaml`): `index.json`,
`samples/<id>/` (two RGB images, cameras, depth, labels on the dense and grid cells, the three heads' raw outputs of all
seeds, a PCA picture of the frozen features, the targets), `tables/`, `curves/`, `q7/`. No GPU, no simulator.

  source envs/server/project_env.sh
  python scripts/affordance/s2_viz_export_bundle.py --config configs/affordance/s2_viz.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from affordance_vla.config import load_config
from affordance_vla.viz.framed import Q7_FRAME
from affordance_vla.viz.selection import failure_type, select_samples

REPO = Path(__file__).resolve().parents[2]
HEADS = ("regression", "grid", "dense")
CAMS = ("robot0_agentview_left", "robot0_agentview_right")
KEEP_COLS = [
    "head",
    "seed",
    "sample",
    "frame",
    "split",
    "part",
    "task",
    "frame_kind",
    "kind",
    "source",
    "named",
    "decoded",
    "found",
    "contact_m",
    "closing_deg",
    "approach_deg",
    "conf",
    "pixel_px",
    "depth_along_ray_m",
    "views_on_target",
    "named_found",
    "named_top",
    "named_top_hit",
    "n_candidates",
    "n_targets",
    "chance_top",
]


def pca_image(feats: np.ndarray, grid: int) -> np.ndarray:
    """(V, g, g, 3) in 0..1: the first three principal components of one frame's frozen patch features (both views)."""
    x = feats.reshape(-1, feats.shape[-1]).astype(np.float32)
    x = x - x.mean(0)
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    p = x @ vt[:3].T
    lo, hi = np.percentile(p, 2, axis=0), np.percentile(p, 98, axis=0)
    return np.clip((p - lo) / np.maximum(hi - lo, 1e-6), 0, 1).reshape(feats.shape[0], grid, grid, 3)


def export_sample(root: Path, cache: dict, i: int, out: Path, seeds: list[int], head_params: dict) -> None:
    f = cache["frames"][i]
    out.mkdir(parents=True, exist_ok=True)
    d = Path(f["dir"])
    for v, cam in enumerate(CAMS):
        img = cv2.imread(str(d / f"rgb_{cam}.png"))
        cv2.imwrite(str(out / f"rgb_{v}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 93])
    depth = np.stack([np.load(d / f"view_{c}.npz")["depth"].astype(np.float32) for c in CAMS])
    arrays = {"K": cache["cams"]["K"][i], "T": cache["cams"]["T"][i], "depth_px": depth.astype(np.float16)}
    for g in ("dense", "grid"):
        arrays |= {f"{g}_{k}": np.asarray(v[i]) for k, v in cache["labels"][g].items()}
    feats = np.load(root / "cache" / "feat_dense.npy", mmap_mode="r")[i]
    arrays["pca_dense"] = pca_image(np.asarray(feats), 16).astype(np.float16)
    np.savez_compressed(out / "frame.npz", **arrays)
    for (h, s), preds in cache["preds"].items():
        np.savez_compressed(out / f"preds_{h}_s{s}.npz", **{k: v[i] for k, v in preds.items()})
    shutil.copy(d / "targets.json", out / "targets.json")
    meta = {
        k: f.get(k) for k in ("sample", "frame", "task", "split", "part", "kind", "lang", "frame_step", "event_step")
    }
    meta |= {"lang": json.loads((d / "targets.json").read_text())["frame"].get("lang"), "head_params": head_params}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))


def export_q7(cfg: dict, w: Path, out: Path) -> None:
    """A few Q7 snapshots (one per task, seeded) with the chosen checkpoint's predictions and the label changes."""
    src = w / cfg["q7_run"]
    z = np.load(src / "snapshots" / "snapshots.npz", allow_pickle=True)
    meta = json.loads((src / "snapshots" / "snapshots_meta.json").read_text())
    pred = np.load(src / "predictions" / f"pred_{cfg['q7_ckpt']}.npz", allow_pickle=True)
    rng = np.random.default_rng(cfg["q7_seed"])
    tasks = sorted({s["task"] for s in meta["snapshots"]})
    pick: list[int] = []
    for t in tasks:
        idx = [k for k, s in enumerate(meta["snapshots"]) if s["task"] == t]
        pick.append(int(rng.choice(idx)))
    pick = sorted(pick)[: cfg["q7_snapshots"]]
    out.mkdir(parents=True, exist_ok=True)
    cols = {
        k: z[k][pick] for k in ("images", "chunk", "gripper", "plan_demo", "plan", "contact", "label_change", "mask")
    }
    np.savez_compressed(out / "snapshots.npz", pred=pred["pred"][pick], variants=pred["variants"], **cols)
    summ = json.loads((src / "q7_summary.json").read_text())
    (out / "meta.json").write_text(
        json.dumps(
            {
                "snapshots": [meta["snapshots"][k] for k in pick],
                "pick": pick,
                "ckpt": cfg["q7_ckpt"],
                "edits": meta["edits"],
                "frame": Q7_FRAME,
                "commit": meta["commit"],
            },
            indent=1,
            default=str,
        )
    )
    (out / "q7_summary.json").write_text(json.dumps(summ, default=str))
    # the cameras of the Q7 images: posed in the robot base frame of AFFO-20, the frame of gripper, contacts and chunks
    cams = json.loads((w / cfg["q7_cameras"]).read_text())
    (out / "cameras_base.json").write_text(
        json.dumps({"frame": Q7_FRAME, "source": cfg["q7_cameras"], "cameras": cams}, indent=1)
    )
    shutil.copy(src / "q7_tables.md", out / "q7_tables.md")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    w = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    root, out = w / cfg["heads_run"], REPO / cfg["bundle"]
    c = root / "cache"
    frames = json.loads((c / "frames.json").read_text())
    rec = json.loads((root / "train_record.json").read_text())
    seeds = sorted({r["seed"] for r in rec["runs"]})
    cache = {
        "frames": frames,
        "cams": dict(np.load(c / "cameras.npz")),
        "labels": {g: dict(np.load(c / f"labels_{g}.npz")) for g in ("dense", "grid")},
        "preds": {(h, s): dict(np.load(root / "preds" / f"{h}_s{s}.npz")) for h in HEADS for s in seeds},
    }
    tr = pd.read_csv(root / "eval" / "target_rows.csv")
    fr = pd.read_csv(root / "eval" / "frame_rows.csv")
    keys = ["head", "seed", "sample", "frame"]
    rows = tr.merge(
        fr[keys + ["named_found", "named_top", "named_top_hit", "n_candidates", "n_targets", "chance_top"]],
        on=keys,
        how="left",
    )
    rows = rows[rows["frame"] == cfg["frame"]][KEEP_COLS]
    picks = select_samples(rows, cfg)
    out.mkdir(parents=True, exist_ok=True)
    params = {r["head"]: r["params"] for r in rec["runs"]}
    index = {
        "samples": [],
        "config": cfg,
        "commit": subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True
        ).stdout.strip(),
        "source": {"heads_run": cfg["heads_run"], "train_commit": rec["commit"], "seeds": seeds},
        "head_params": params,
    }
    lookup = {(f["sample"], f["frame"]): k for k, f in enumerate(frames)}
    for p in picks:
        i = lookup[(p["sample"], cfg["frame"])]
        sid = f"{p['sample']}_{cfg['frame']}"
        export_sample(root, cache, i, out / "samples" / sid, seeds, params)
        index["samples"].append(p | {"id": sid, "cache_index": i})
    pool = rows[rows["named"] == 1]
    pool = pool.assign(failure=[failure_type(r) for r in pool.to_dict("records")])
    (out / "tables").mkdir(exist_ok=True)
    pool[pool["source"] == "demo"].to_csv(out / "tables" / "target_rows.csv.gz", index=False)
    (out / "curves").mkdir(exist_ok=True)
    for h in HEADS:
        for s in seeds:
            shutil.copy(root / "heads" / f"{h}_s{s}_history.json", out / "curves")
    shutil.copy(root / "train_record.json", out / "curves" / "train_record.json")
    export_q7(cfg, w, out / "q7")
    (out / "index.json").write_text(json.dumps(index, indent=1, default=str))
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e6
    print(f"bundle {out}: {len(index['samples'])} samples, {size:.1f} MB")
    if size > cfg["max_mb"]:
        raise SystemExit(f"bundle is {size:.1f} MB, over the {cfg['max_mb']} MB limit")


if __name__ == "__main__":
    main()
