"""S2-1 step 5 (CPU): decode every head's outputs with the module's decoder and score them against the true targets.

For each head, seed and test frame (every frame that is not a training or validation frame, all three frame kinds):
decode, match, score (`affordance_vla/affordance/heads/evaluate.py`). Writes to `<out>/eval/`: `frame_rows.csv`,
`target_rows.csv`, `cand_rows.csv` (one row each per frame, scored target, kept candidate; with head, seed, frame,
split,
kind) and `field_rows.csv` (the contact-depth error of the head at the cell of the demonstrated contact).

  source envs/server/project_env.sh; python scripts/affordance/s2_1_eval.py --config configs/affordance/s2_1_heads.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from affordance_vla.affordance import record as rec
from affordance_vla.affordance.heads.data import GRID_PATCH
from affordance_vla.affordance.heads.evaluate import evaluate_frame
from affordance_vla.affordance.heads.predict import decode_head_frame
from affordance_vla.affordance.schema import Camera
from affordance_vla.config import load_config

REPO = Path(__file__).resolve().parents[2]
SIZE = 224
CAMS = ("robot0_agentview_left", "robot0_agentview_right")
STATE: dict = {}


def cameras_of(K: np.ndarray, T: np.ndarray) -> list[Camera]:
    return [Camera(CAMS[v], K[v].astype(float), T[v].astype(float), (SIZE, SIZE)) for v in range(2)]


def frame_targets_of(d: Path) -> list[dict]:
    data = json.loads((d / "targets.json").read_text())
    return [
        {
            "record": rec.Record.from_dict(t["record"]),
            "kind": t["kind"],
            "source": t["source"],
            "named": t["named"],
            "inst": t["inst"],
            "contact_on_target": t["contact_on_target"],
        }
        for t in data["targets"]
    ]


def init(
    root: str,
    heads: list[str],
    seeds: list[int],
    cache: str | None = None,
    sensor_depth: str | None = None,
    preds: str | None = None,
) -> None:
    """`cache`, `preds`: another run's cache and predictions (read only); `sensor_depth`: a `.npy` of the sensor's depth
    per cell to decode on instead of the labels' (AFFO-60); all off by default, which is S2-1."""
    c = Path(cache) if cache else Path(root) / "cache"
    STATE["frames"] = json.loads((c / "frames.json").read_text())
    STATE["cams"] = dict(np.load(c / "cameras.npz"))
    STATE["labels"] = {g: dict(np.load(c / f"labels_{g}.npz")) for g in ("dense", "grid")}
    STATE["sensor_depth"] = np.load(sensor_depth) if sensor_depth else None
    pdir = Path(preds or Path(root) / "preds")
    STATE["preds"] = {(h, s): dict(np.load(pdir / f"{h}_s{s}.npz")) for h in heads for s in seeds}


def one(args) -> tuple[list, list, list, list]:
    i, head, seed = args
    f, patch = STATE["frames"][i], GRID_PATCH[head]
    out = {k: v[i] for k, v in STATE["preds"][(head, seed)].items()}
    cams = cameras_of(STATE["cams"]["K"][i], STATE["cams"]["T"][i])
    lab = STATE["labels"]["dense" if head == "dense" else "grid"]
    depth_px = None
    if head == "regression":
        depth_px = [np.load(Path(f["dir"]) / f"view_{c}.npz")["depth"].astype(np.float32) for c in CAMS]
    depth_cell = lab["depth"][i] if STATE["sensor_depth"] is None or head != "dense" else STATE["sensor_depth"][i]
    cands, sel, _ = decode_head_frame(head, out, cams, patch, depth_cell, depth_px)
    valid = STATE["labels"]["dense"]["valid"][i]
    cand_patch = 1 if head == "regression" else patch
    frame, rows, cand_rows = evaluate_frame(cands, sel, frame_targets_of(Path(f["dir"])), cams, valid, 14, cand_patch)
    base = {
        "head": head,
        "seed": seed,
        "sample": f["sample"],
        "frame": f["frame"],
        "split": f["split"],
        "part": f["part"],
        "task": f["task"],
        "frame_kind": f["kind"],
    }
    depth_row = []
    if head != "regression":  # the head's contact depth at the cell of the demonstrated contact, per view
        named = lab["named"][i].astype(np.float32)
        for v in range(2):
            if named[v].max() > 0.3:
                r, c = np.unravel_index(int(named[v].argmax()), named[v].shape)
                err = abs(float(out["cdepth"][v][r, c]) - float(lab["cdepth"][i][v][r, c]))
                depth_row.append(base | {"view": v, "cdepth_err_m": err})
    return [base | frame], [base | r for r in rows], [base | r for r in cand_rows], depth_row


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = sorted({k for r in rows for k in r})
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--parts", nargs="*", default=None, help="parts of the cache to score (default: test, seen_test)")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    root = work / cfg["out"]
    cache = str(work / cfg["cache"]) if cfg.get("cache") else None
    sensor = work / cfg["sensor_depth_file"] if cfg.get("sensor_depth_file") else None
    sensor = sensor or (root / "sensor_depth_dense.npy" if cfg.get("sensor_depth") else None)
    preds = str(work / cfg["preds"]) if cfg.get("preds") else None
    init(str(root), cfg["heads"], cfg["seeds"], cache, str(sensor) if sensor else None, preds)
    parts = args.parts or (cfg.get("eval") or {}).get("parts") or ["test", "seen_test"]
    idx = [i for i, f in enumerate(STATE["frames"]) if f["part"] in parts]
    jobs = [(i, h, s) for h in cfg["heads"] for s in cfg["seeds"] for i in idx]
    print(
        len(idx),
        "frames x",
        len(cfg["heads"]),
        "heads x",
        len(cfg["seeds"]),
        "seeds =",
        len(jobs),
        "decodes",
        flush=True,
    )
    with mp.get_context("fork").Pool(args.workers) as pool:
        res = pool.map(one, jobs, chunksize=16)
    out = root / "eval"
    out.mkdir(parents=True, exist_ok=True)
    for k, name in enumerate(("frame_rows", "target_rows", "cand_rows", "field_rows")):
        write_csv(out / f"{name}.csv", [r for part in res for r in part[k]])
    print("written", out, flush=True)


if __name__ == "__main__":
    main()
