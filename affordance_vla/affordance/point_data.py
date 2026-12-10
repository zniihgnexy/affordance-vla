"""The cache the point head trains on (AFFO-72, S5-3): one point set per training frame, plus frozen VLM features.

`<cache>/frames.json` lists the frames; the arrays are plain `.npy` (N frames, n points): `xyz` float32, `rgb` uint8,
`normal` and the labels `score`, `dir6`, `appr` float16, `inst` int16, `cell` int16 (index into the frame's 2 x 256
patch features), `pad` bool; `feats.npy` (N, 2, 256, 1024) float16 (written by the GPU step), `text.npy` one
standardised
instruction embedding per distinct instruction and `frames[i]["text"]` the row. Built by `scripts/affordance/
s5_3_build_cache.py` from the frame files of `s5_3_render_frames.py`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from affordance_vla.affordance import point_cloud as pc

CENTRE = np.array([0.35, 0.0, 0.7], np.float32)  # the model sees (xyz - CENTRE) / SCALE
SCALE = 0.5
ARRAYS = {
    "xyz": np.float32,
    "rgb": np.uint8,
    "normal": np.float16,
    "cell": np.int16,
    "pad": bool,
    "score": np.float16,
    "dir6": np.float16,
    "appr": np.float16,
    "inst": np.int16,
}


def frame_points(npz_path: Path | str, cfg: dict, seed: int) -> dict:
    """The point set and the labels at its points of one frame file (`sim/s5_3_frames.py` layout)."""
    with np.load(npz_path, allow_pickle=False) as z:
        inputs = {k: z[k] for k in ("rgb", "depth", "K", "T")}
        labels = {k: z[k] for k in ("score", "dir6", "appr", "inst")}
    ps = pc.sample_points(inputs, cfg, seed)
    return {**ps, **pc.gather_labels(ps, labels)}


def rot_z(deg: np.ndarray) -> torch.Tensor:
    """(B, 3, 3) rotations about the base frame's vertical axis."""
    a = torch.as_tensor(np.radians(deg), dtype=torch.float32)
    c, s, z, o = torch.cos(a), torch.sin(a), torch.zeros_like(a), torch.ones_like(a)
    return torch.stack([c, -s, z, s, c, z, z, z, o], dim=-1).reshape(-1, 3, 3)


def rotate_sym6(d6: torch.Tensor, rot: torch.Tensor) -> torch.Tensor:
    """(B, N, 6) sym6 (xx, yy, zz, xy, xz, yz) of l l^T rotated by `rot` (B, 3, 3): R M R^T."""
    b, n, _ = d6.shape
    m = torch.zeros(b, n, 3, 3, dtype=d6.dtype, device=d6.device)
    for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))):
        m[..., i, j] = d6[..., k]
        m[..., j, i] = d6[..., k]
    m = rot[:, None] @ m @ rot.transpose(1, 2)[:, None]
    return torch.stack([m[..., 0, 0], m[..., 1, 1], m[..., 2, 2], m[..., 0, 1], m[..., 0, 2], m[..., 1, 2]], dim=-1)


class PointData:
    """Frames of the cache by index; `batch` returns tensors on `device` (with the augmentation if asked)."""

    def __init__(self, cache: Path | str, with_feats: bool = True):
        c = Path(cache)
        self.frames = json.loads((c / "frames.json").read_text())
        self.a = {k: np.load(c / f"{k}.npy", mmap_mode="r") for k in ARRAYS}
        # read in one sequential pass: random reads of the memory map from the NAS ran at about 3 MB/s
        self.feats = np.load(c / "feats.npy") if with_feats and (c / "feats.npy").exists() else None
        self.text = np.load(c / "text.npy")
        self.text_row = np.array([f["text"] for f in self.frames])

    def __len__(self) -> int:
        return len(self.frames)

    def select(self, **where) -> np.ndarray:
        return np.array([i for i, f in enumerate(self.frames) if all(f.get(k) == v for k, v in where.items())], int)

    def batch(self, idx, device, vlm: bool = True, augment: dict | None = None, rng=None) -> dict:
        idx = np.sort(np.asarray(idx))
        g = {
            k: torch.from_numpy(
                np.stack([np.asarray(v[i]) for i in idx]).astype(np.float32 if k not in ("pad", "inst") else v.dtype)
            )
            for k, v in self.a.items()
            if k != "cell"
        }
        xyz, normal, appr, dir6 = g["xyz"], g["normal"], g["appr"], g["dir6"]
        if augment:
            rot = rot_z(rng.uniform(-augment["rot_z_deg"], augment["rot_z_deg"], len(idx)))
            xyz, normal, appr = (torch.einsum("bij,bnj->bni", rot, x) for x in (xyz, normal, appr))
            dir6 = rotate_sym6(dir6, rot)
            xyz = xyz + torch.from_numpy(rng.normal(0, augment["jitter_m"], xyz.shape).astype(np.float32))
        out = {
            "xyz": ((xyz - torch.from_numpy(CENTRE)) / SCALE).to(device),
            "attr": torch.cat([g["rgb"] / 255.0 - 0.5, normal], dim=-1).to(device),
            "text": torch.from_numpy(self.text[self.text_row[idx]]).to(device),
            "score": g["score"].to(device),
            "inst": g["inst"].to(device),
            "pad": g["pad"].to(device),
            "dir6": dir6.to(device),
            "appr": appr.to(device),
            "vlm": None,
        }
        if vlm:
            if self.feats is None:
                raise FileNotFoundError("feats.npy is missing: run s5_3_features.py first")
            # the patch features of the batch go to the device as they are (float16, (B, 512, D)); each point takes its
            # patch there. (A numpy take_along_axis here broadcast the index to (B, N, D) and cost 2.6 s a batch.)
            cell = torch.from_numpy(np.stack([np.asarray(self.a["cell"][i]) for i in idx]).astype(np.int64)).to(device)
            fr = torch.from_numpy(np.stack([np.asarray(self.feats[i]).reshape(-1, self.feats.shape[-1]) for i in idx]))
            fr = fr.to(device)
            out["vlm"] = torch.gather(fr, 1, cell[..., None].expand(-1, -1, fr.shape[-1])).float()
        return out
