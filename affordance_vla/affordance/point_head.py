"""The point-cloud affordance head (AFFO-72, S5-3): a small PointNet++-style network in plain PyTorch.

No compiled extensions: neighbours come from `torch.cdist` + `topk`, centres are the first points of the (shuffled) set.
Per point it reads xyz, RGB, the normal and, optionally, the frozen VLM feature of the patch the point's pixel falls in;
per frame it reads one instruction embedding (frozen, the S2-1 extractor). Outputs per point (raw):

  score   logit of the interactable score (0..1 after the sigmoid)
  dir     (6) the closing line as the symmetric matrix l l^T (sym6 order), as the S3-2 head
  appr    (3) approach direction (unnormalised)
  sel     logit that the point belongs to the instruction's target (the instruction's projection on the point feature)

Layers: point embedding -> set abstraction 1 (centres[0] centres, k neighbours among all points) -> set abstraction 2
(centres[1] centres among the first) -> a global max feature -> feature propagation back to the first level and to every
point (inverse-distance weights of the 3 nearest). Parameter count is reported by `count_parameters` (limit 5 M).
"""

from __future__ import annotations

import math

import torch
from torch import nn

N_OUT = 1 + 6 + 3  # score, dir, appr (sel is separate)


def knn(query: torch.Tensor, ref: torch.Tensor, k: int) -> torch.Tensor:
    """Indices (B, Q, k) of the k nearest points of `ref` (B, R, 3) to each point of `query` (B, Q, 3)."""
    return torch.cdist(query, ref).topk(k, dim=-1, largest=False).indices


def gather(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """x (B, R, C), idx (B, Q, k) -> (B, Q, k, C)."""
    b, q, k = idx.shape
    flat = idx.reshape(b, q * k, 1).expand(-1, -1, x.shape[-1])
    return torch.gather(x, 1, flat).reshape(b, q, k, x.shape[-1])


def mlp(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, o), nn.LayerNorm(o), nn.GELU())


class SetAbstraction(nn.Module):
    """Features of `centres` points from the k nearest points of the reference set: MLP over [feature, offset], max."""

    def __init__(self, c_in: int, c_out: int, k: int):
        super().__init__()
        self.k = k
        self.f1, self.f2 = mlp(c_in + 3, c_out), mlp(c_out, c_out)

    def forward(self, xyz_c: torch.Tensor, xyz: torch.Tensor, feat: torch.Tensor) -> torch.Tensor:
        idx = knn(xyz_c, xyz, self.k)
        rel = gather(xyz, idx) - xyz_c[:, :, None]
        h = self.f2(self.f1(torch.cat([gather(feat, idx), rel], dim=-1)))
        return h.max(dim=2).values


class Propagate(nn.Module):
    """Features of fine points from coarse ones (inverse-distance weights of the 3 nearest) plus the fine skip
    features."""

    def __init__(self, c_coarse: int, c_skip: int, c_out: int):
        super().__init__()
        self.f1, self.f2 = mlp(c_coarse + c_skip, c_out), mlp(c_out, c_out)

    def forward(
        self, xyz_f: torch.Tensor, xyz_c: torch.Tensor, feat_c: torch.Tensor, skip: torch.Tensor
    ) -> torch.Tensor:
        d = torch.cdist(xyz_f, xyz_c)
        dist, idx = d.topk(3, dim=-1, largest=False)
        w = 1.0 / (dist + 1e-4)
        w = w / w.sum(-1, keepdim=True)
        up = (gather(feat_c, idx) * w[..., None]).sum(2)
        return self.f2(self.f1(torch.cat([up, skip], dim=-1)))


class PointHead(nn.Module):
    """`xyz` (B, N, 3), `attr` (B, N, 6: rgb - 0.5, normal), `vlm` (B, N, F) or None, `text` (B, T)."""

    def __init__(
        self,
        text_dim: int,
        vlm_dim: int = 0,
        width: int = 128,
        feat_proj: int = 64,
        text_proj: int = 64,
        dropout: float = 0.1,
        k: int = 16,
        centres: tuple[int, int] = (1024, 256),
        text_dropout: float = 0.3,
    ):
        super().__init__()
        self.centres, self.width = tuple(centres), width
        self.vlm = nn.Sequential(nn.LayerNorm(vlm_dim), nn.Linear(vlm_dim, feat_proj), nn.GELU()) if vlm_dim else None
        c0 = 3 + 6 + (feat_proj if vlm_dim else 0)
        self.embed = nn.Sequential(mlp(c0, width), mlp(width, width))
        self.sa1 = SetAbstraction(width, 2 * width, k)
        self.sa2 = SetAbstraction(2 * width, 2 * width, k)
        self.glob = mlp(2 * width, 2 * width)
        self.fp2 = Propagate(2 * width + 2 * width, 2 * width, 2 * width)
        self.fp1 = Propagate(2 * width, width, width)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(width, N_OUT)
        self.text_drop = nn.Dropout(text_dropout)
        self.query = nn.Linear(text_dim, text_proj)
        self.key = nn.Linear(width, text_proj, bias=False)
        self.sel_bias = nn.Parameter(torch.zeros(1))

    def forward(self, xyz, attr, vlm, text) -> dict[str, torch.Tensor]:
        m1, m2 = self.centres
        parts = [xyz, attr]
        if self.vlm is not None:
            parts.append(self.vlm(vlm))
        f0 = self.embed(torch.cat(parts, dim=-1))  # (B, N, w)
        x1, x2 = xyz[:, :m1], xyz[:, :m1][:, :m2]
        f1 = self.sa1(x1, xyz, f0)  # (B, m1, 2w)
        f2 = self.sa2(x2, x1, f1)  # (B, m2, 2w)
        g = self.glob(f2).max(dim=1).values  # (B, 2w)
        f2 = torch.cat([f2, g[:, None].expand(-1, f2.shape[1], -1)], dim=-1)
        f1 = self.fp2(x1, x2, f2, f1)
        f0 = self.fp1(xyz, x1, f1, f0)
        h = self.drop(f0)
        o = self.out(h)
        q = self.query(self.text_drop(text))
        sel = torch.einsum("bnq,bq->bn", self.key(h), q) / math.sqrt(q.shape[-1]) + self.sel_bias
        return {"score": o[..., 0], "dir": o[..., 1:7], "appr": o[..., 7:10], "sel": sel}


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
