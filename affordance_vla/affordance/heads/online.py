"""One frame in, one `interaction_record/v1` out: the deployed path of the dense map head (AFFO-60, S3-2).

Two rendered views and the instruction -> frozen Qwen3-VL features (`QwenFeatures`, the same extractor and the same
224 px frames as S2-1) -> the residual-depth dense head -> the module's deterministic decoder -> candidates; the one the
instruction's selection output ranks first becomes the record's selected grasp. The only depth the path reads is the
sensor's (`sensor_depth_cells`: no instance ids). Frames: cameras and record are in `S2_1_FRAME`; the record says so in
`meta["frame_tag"]`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from affordance_vla.affordance.decode import Candidate
from affordance_vla.affordance.heads.data import GRID_PATCH
from affordance_vla.affordance.heads.layers import build_head
from affordance_vla.affordance.heads.predict import decode_head_frame
from affordance_vla.affordance.heads.sensor import sensor_depth_cells
from affordance_vla.affordance.record import Record
from affordance_vla.affordance.schema import Camera
from affordance_vla.affordance.templates import record_from_candidates
from affordance_vla.viz.framed import S2_1_FRAME

HEAD = "dense"


@dataclass
class MapResult:
    candidates: list[Candidate]
    selection: np.ndarray  # the instruction's score of each candidate
    chosen: int | None  # index of the candidate ranked first by the selection output
    record: Record | None  # all candidates as grasps, `selected` = the chosen one; None if nothing was decoded


class OnlineMap:
    """`features`: an object with `images(list of uint8 HxWx3) -> (patch (n, 256, 1024), merged)` and
    `instructions(list of str) -> (n, 2560)` (`affordance_vla.training.afford_qwen_features.QwenFeatures`);
    `text_stats`: (mean, std) over the instructions the head was trained with (the S2-1 cache's standardisation)."""

    def __init__(self, features, state_dict: dict, text_stats: tuple[np.ndarray, np.ndarray], device: str = "cuda"):
        self.features, self.device = features, device
        self.mean, self.std = text_stats
        self.model = build_head(HEAD, 1024, 16, len(self.mean), dim=256, dropout=0.1, residual=True).to(device)
        self.model.load_state_dict(state_dict)
        self.model.eval()

    def text(self, lang: str) -> np.ndarray:
        return ((self.features.instructions([lang])[0] - self.mean) / (self.std + 1e-6)).astype(np.float32)

    @torch.no_grad()
    def raw_output(self, rgb: np.ndarray, depth_cells: np.ndarray, lang: str) -> dict[str, np.ndarray]:
        patch, _ = self.features.images([rgb[0], rgb[1]])  # (2, 256, 1024)
        feats = patch.float().reshape(1, 2, 256, 1024).to(self.device)
        text = torch.from_numpy(self.text(lang))[None].to(self.device)
        depth = torch.from_numpy(depth_cells.astype(np.float32))[None].to(self.device)
        return {k: v[0].float().cpu().numpy() for k, v in self.model(feats, text, depth).items()}

    def predict(self, rgb: np.ndarray, depth_px: np.ndarray, lang: str, cameras: list[Camera], meta: dict) -> MapResult:
        """`rgb` (2, H, W, 3) uint8, `depth_px` (2, H, W) the sensor's z-depth (0 = no geometry)."""
        patch = GRID_PATCH[HEAD]
        depth_cells = np.stack([sensor_depth_cells(d, patch) for d in depth_px])
        out = self.raw_output(rgb, depth_cells, lang)
        cands, sel, _ = decode_head_frame(HEAD, out, cameras, patch, depth_cells)
        if not cands:
            return MapResult([], np.zeros(0), None, None)
        chosen = int(np.argmax(sel))
        record = record_from_candidates(cands, {}, meta | {"frame_tag": S2_1_FRAME})[0]
        return MapResult(cands, np.asarray(sel, float), chosen, record.with_selected(f"c{chosen}"))


def text_stats_of(features, langs: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of the instruction embeddings over `langs` (S2-1 standardised its 373
    instructions)."""
    emb = features.instructions(langs)
    return emb.mean(0), emb.std(0)
