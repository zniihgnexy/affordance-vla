"""The cache the heads train and are tested on (written by `scripts/affordance/s2_1_build_cache.py`): frames x views.

`<cache>/frames.json` lists the frames; the arrays are plain `.npy` / `.npz` files, so any encoder's features can be put
in the same layout (`feat_<grid>.npy` (N, V, g*g, C) float16, `labels_<grid>.npz` the layers of `targets.frame_targets`
stacked over frames, `cameras.npz` K and T, `named.npz` the demonstrated record per frame, `text.npy` one embedding per
distinct instruction and `frames[i]["text"]` the row).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

GRID_PATCH = {"dense": 14, "grid": 28, "regression": 28}  # pixels of the 224 px render per cell of the head's grid
FEATURE = {"dense": "dense", "grid": "grid", "regression": "grid"}  # which feature file a head reads
LABEL = {"dense": "dense", "grid": "grid", "regression": "grid"}


class HeadData:
    """Features, labels and targets of all frames, indexed by frame number."""

    def __init__(self, cache: Path | str, head: str, sensor_depth: Path | str | None = None):
        """`sensor_depth`: an optional `.npy` (N, V, g, g) of the sensor's depth per cell (AFFO-60): batches then carry
        it as `t["sdepth"]`, for a residual-depth head."""
        c = Path(cache)
        self.head, self.patch = head, GRID_PATCH[head]
        self.frames = json.loads((c / "frames.json").read_text())
        self.feats = np.load(c / f"feat_{FEATURE[head]}.npy", mmap_mode="r")
        self.labels = dict(np.load(c / f"labels_{LABEL[head]}.npz"))
        self.cams = dict(np.load(c / "cameras.npz"))
        self.named = dict(np.load(c / "named.npz"))
        self.text = np.load(c / "text.npy")
        self.text_row = np.array([f["text"] for f in self.frames])
        self.grid = int(round(self.feats.shape[2] ** 0.5))
        self.sdepth = None if sensor_depth is None else np.load(sensor_depth)

    def __len__(self) -> int:
        return len(self.frames)

    def select(self, **where) -> np.ndarray:
        """Indices of the frames whose entries match, e.g. `select(frame="far30", split="seen", part="train")`."""
        return np.array([i for i, f in enumerate(self.frames) if all(f.get(k) == v for k, v in where.items())], int)

    def batch(self, idx, device) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        idx = np.sort(np.asarray(idx))  # memmap reads are fastest in order
        feats = torch.from_numpy(np.asarray(self.feats[idx], dtype=np.float32)).to(device)
        text = torch.from_numpy(self.text[self.text_row[idx]]).to(device)
        t = {
            k: torch.from_numpy(np.asarray(v[idx], dtype=np.float32)).to(device)
            for k, v in self.labels.items()
            if k not in ("inst", "depth")
        }
        t["K"] = torch.from_numpy(self.cams["K"][idx]).to(device)
        t["T"] = torch.from_numpy(self.cams["T"][idx]).to(device)
        if self.sdepth is not None:
            t["sdepth"] = torch.from_numpy(np.asarray(self.sdepth[idx], dtype=np.float32)).to(device)
        t["valid"], t["field_ok"] = t["valid"] > 0.5, t["field_ok"] > 0.5
        for k, v in self.named.items():
            t[k] = torch.from_numpy(np.asarray(v[idx], dtype=np.float32)).to(device)
        return feats, text, t
