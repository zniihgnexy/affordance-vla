"""The S5 offline benchmark: its files, its manifest and its truth (AFFO-71, S5-2; numpy only, no simulator).

Layout under `$W/runs/rc365_category/s5_bench_v1/`:
  frames/<cell>_<index>.npz   what `affordance_vla.sim.s5_bench_frames.export_frame` wrote (images, depth, cameras,
                              segmentation, truth record)
  truth/<cell>_<index>.json   the small part scoring needs: the truth record, the instruction, the seed, the scene
  manifest.json               the frame list, the commit and the SHA-256 of every file
A method writes `<method_dir>/<cell>_<index>.json` = `{"record": <interaction_record/v1 or null>, "status": ...}`;
`s5_score.py` scores such directories against the truth files and nothing else.

The truth is for scoring and drawing only. A prediction never reads `truth/`, the segmentation, the target mask or the
instance names (`NOT_INPUTS`); `scripts/affordance/s5_check_blind.py` checks that.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

# what a frame file holds (written by the simulator side)
VIEW_KEYS = ("rgb", "depth", "K", "T")  # the inputs of a prediction: two cameras, metres, base-frame poses
NOT_INPUTS = (
    "geom",
    "target_mask",
    "truth_record",
    "gt_contact_base",
    "gt_contact_world",
    "target_name",
    "describe",
    "frame_origin_base",
    "frame_axes_base",
    "frame_scale",
    "shape",
    "handle_reach",
    "handle_reference",
)
FRAME_KEYS = (*VIEW_KEYS, *NOT_INPUTS, "s21_R", "s21_t", "lang", "frame_sha", "cell", "task", "seed", "index")
# a frame of a mug cell also has handle_reach and handle_reference; a drawer-handle frame does not
TRUTH_KEYS = ("truth_record", "lang", "describe", "target_name", "task", "seed", "index", "cell", "frame_sha")
STATUSES = ("ok", "handle_not_visible", "no_target", "no_record")


def frame_name(cell: str, index: int) -> str:
    return f"{cell}_{index:03d}"


def frame_files(root: Path | str, cells: list[str] | None = None) -> list[Path]:
    files = sorted((Path(root) / "frames").glob("*.npz"))
    return [f for f in files if cells is None or f.stem.rsplit("_", 1)[0] in cells]


def load_inputs(path: Path | str) -> dict:
    """The input part of a frame (`VIEW_KEYS` plus the instruction and the base pose the S3-2 head needs): nothing else
    is read from the file, so a prediction made from this cannot see the truth."""
    with np.load(path, allow_pickle=False) as z:
        keys = (*VIEW_KEYS, "s21_R", "s21_t", "lang", "frame_sha", "cell", "index", "seed")
        out = {k: z[k] for k in keys}
    for k in ("lang", "frame_sha", "cell"):
        out[k] = str(out[k])
    out["index"], out["seed"] = int(out["index"]), int(out["seed"])
    return out


def load_frame(path: Path | str) -> dict:
    """Every key of a frame file (for drawing and for the upper-bound reference)."""
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    for k in ("lang", "frame_sha", "cell", "task", "target_name", "truth_record", "describe", "shape"):
        if k in out:
            out[k] = str(out[k])
    out["index"], out["seed"] = int(out["index"]), int(out["seed"])
    return out


def sha256(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_truth(frame_path: Path, truth_dir: Path) -> Path:
    """`truth/<name>.json` from a frame file."""
    f = load_frame(frame_path)
    out = truth_dir / (frame_path.stem + ".json")
    body = {k: (json.loads(f[k]) if k in ("truth_record", "describe") else f[k]) for k in TRUTH_KEYS}
    out.write_text(json.dumps(body, indent=1))
    return out


def build_manifest(root: Path | str, commit: str, cells: list[str], episodes: int) -> dict:
    """Write the truth files and return the manifest of the frames of `cells` (every index 0..episodes-1 must exist)."""
    root = Path(root)
    (root / "truth").mkdir(exist_ok=True)
    frames, missing = [], []
    for cell in cells:
        for i in range(episodes):
            path = root / "frames" / (frame_name(cell, i) + ".npz")
            if not path.exists():
                missing.append(path.name)
                continue
            truth = write_truth(path, root / "truth")
            z = json.loads(truth.read_text())
            frames.append(
                {
                    "name": path.stem,
                    "cell": cell,
                    "index": i,
                    "seed": z["seed"],
                    "task": z["task"],
                    "scene": z["describe"],
                    "frame_sha": z["frame_sha"],
                    "frame_file": f"frames/{path.name}",
                    "frame_file_sha256": sha256(path),
                    "truth_file": f"truth/{truth.name}",
                    "truth_file_sha256": sha256(truth),
                }
            )
    if missing:
        raise FileNotFoundError(f"{len(missing)} frames missing, e.g. {missing[:3]}")
    return {
        "name": "s5_bench_v1",
        "commit": commit,
        "cells": cells,
        "episodes_per_cell": episodes,
        "n_frames": len(frames),
        "views": "robot0_agentview_left and _right, 224 px (rc365_map_frames.render_views), depth in metres",
        "frames": frames,
    }


def verify_manifest(root: Path | str) -> list[str]:
    """Names of the files whose hash no longer matches the manifest (empty when everything is as written)."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    bad = []
    for f in manifest["frames"]:
        for key in ("frame_file", "truth_file"):
            if sha256(root / f[key]) != f[key + "_sha256"]:
                bad.append(f[key])
    return bad
