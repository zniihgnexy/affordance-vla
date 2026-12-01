"""A small point-set encoder of the sphere surface, trained with a supervised contrastive loss (AFFO-32, A2). CPU only.

Input per sample: the S1 point set of one moment (K points, 9 features: x y z / r, normal, is_target, finger distance /
r, mask; `rc365_interaction.point_set`), optionally with a side vector (the S2-S4 blocks). A PointNet (shared MLP,
masked max-pool) and a small head give a unit-length embedding. Samples are the five moments of each training event;
the label is the event's action type; two samples are positives when they have the same type and come from different
groups (a different kitchen, or for mugs a different instance), so the embedding is pushed to agree across kitchens
and instances, not within one scene. Training sees training events only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

EMBED_DIM = 64
POINT_FEATURES = 9


class PointEncoder(nn.Module):
    def __init__(self, side_dim: int = 0, embed_dim: int = EMBED_DIM):
        super().__init__()
        self.point = nn.Sequential(
            nn.Linear(POINT_FEATURES - 1, 64), nn.ReLU(), nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 256)
        )
        self.head = nn.Sequential(nn.Linear(256 + side_dim, 128), nn.ReLU(), nn.Linear(128, embed_dim))

    def forward(self, points: torch.Tensor, side: torch.Tensor | None = None) -> torch.Tensor:
        mask = points[..., -1] > 0.5
        h = self.point(points[..., :-1]).masked_fill(~mask[..., None], -1e4)
        pooled = h.max(dim=1).values * mask.any(dim=1, keepdim=True)  # an empty sphere pools to zeros
        if side is not None:
            pooled = torch.cat([pooled, side], dim=1)
        return F.normalize(self.head(pooled), dim=1)


def supcon_loss(z: torch.Tensor, labels: torch.Tensor, groups: torch.Tensor, temperature: float) -> torch.Tensor:
    """Supervised contrastive loss: positives are other samples of the same label from a different group."""
    sim = z @ z.T / temperature
    n = len(z)
    self_mask = torch.eye(n, dtype=torch.bool)
    positive = (labels[:, None] == labels[None]) & (groups[:, None] != groups[None])
    sim = sim.masked_fill(self_mask, -1e9)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    has_positive = positive.any(dim=1)
    mean_pos = (log_prob * positive).sum(dim=1) / positive.sum(dim=1).clamp(min=1)
    return -mean_pos[has_positive].mean()


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 60
    batch: int = 256
    lr: float = 2e-3
    decay: float = 1e-4
    temperature: float = 0.1
    jitter: float = 0.02  # of the radius, added to the point positions while training
    seed: int = 0


def train_encoder(
    points: np.ndarray, labels: np.ndarray, groups: np.ndarray, cfg: TrainConfig, side: np.ndarray | None = None
) -> PointEncoder:
    """Train on (n, K, 9) point sets with integer `labels` and `groups` (and an optional (n, d) side vector)."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = PointEncoder(0 if side is None else side.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.decay)
    tp = torch.as_tensor(points, dtype=torch.float32)
    ts = None if side is None else torch.as_tensor(side, dtype=torch.float32)
    tl, tg = torch.as_tensor(labels), torch.as_tensor(groups)
    for _ in range(cfg.epochs):
        order = rng.permutation(len(points))
        for start in range(0, len(order), cfg.batch):
            idx = torch.as_tensor(order[start : start + cfg.batch])
            if len(idx) < 8:
                continue
            batch = tp[idx].clone()
            batch[..., :3] += cfg.jitter * torch.randn_like(batch[..., :3]) * batch[..., -1:]
            loss = supcon_loss(model(batch, None if ts is None else ts[idx]), tl[idx], tg[idx], cfg.temperature)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def embed(model: PointEncoder, points: np.ndarray, side: np.ndarray | None = None) -> np.ndarray:
    tp = torch.as_tensor(points, dtype=torch.float32)
    ts = None if side is None else torch.as_tensor(side, dtype=torch.float32)
    return np.concatenate(
        [model(tp[i : i + 512], None if ts is None else ts[i : i + 512]).numpy() for i in range(0, len(points), 512)]
    )
