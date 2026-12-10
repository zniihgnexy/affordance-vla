"""The three heads. All read cached features of a frozen encoder plus an instruction embedding (also from the frozen
VLM).

- `CellHead` (used twice): per-cell outputs on the encoder's feature grid, both views. The *dense* head reads the
  16 x 16 grid of the encoder's 16 px patches before they are merged (1024-d); the *grid* head reads the 8 x 8 grid
  after the 2 x 2 merge (2560-d, what the language model sees). Same trunk and outputs, only the grid and the width
  differ, so the comparison is about resolution.
- `RegressionHead`: a small transformer over all tokens of both views and the instruction; it regresses the record of
  the named target directly (no map).

Outputs are raw (logits and unnormalised vectors); `predict.py` and `losses.py` turn them into maps and losses.
"""

from __future__ import annotations

import math

import torch
from torch import nn

N_CELL_OUT = 1 + 6 + 3 + 1 + 2 + 1  # score logit, dir (sym 3x3), approach, contact depth, offset, confidence logit
N_REG_OUT = 3 + 6 + 3 + 1 + 1  # point, dir, approach, "named target in view" logit, confidence logit


class CellHead(nn.Module):
    """Per-cell maps of one grid. `feats` (B, V, g*g, in_dim), `text` (B, text_dim) -> dict of (B, V, ..., g, g)."""

    def __init__(
        self,
        in_dim: int,
        grid: int,
        text_dim: int,
        dim: int = 256,
        n_views: int = 2,
        dropout: float = 0.1,
        query_dim: int = 64,
        text_dropout: float = 0.3,
        residual: bool = False,
    ):
        super().__init__()
        self.grid, self.dim, self.residual = grid, dim, residual  # residual: contact depth = sensor depth + output
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, dim)
        self.pos = nn.Parameter(torch.randn(n_views, grid * grid, dim) * 0.02)
        self.drop = nn.Dropout(dropout)
        self.convs = nn.ModuleList(
            nn.Sequential(nn.Conv2d(dim, dim, 3, padding=1), nn.GroupNorm(8, dim), nn.GELU()) for _ in range(2)
        )
        self.out = nn.Conv2d(dim, N_CELL_OUT, 1)
        # the learned projection of the instruction onto the cell features: both go to a small shared space
        self.text_drop = nn.Dropout(text_dropout)
        self.query = nn.Linear(text_dim, query_dim)
        self.key = nn.Linear(dim, query_dim, bias=False)
        self.sel_bias = nn.Parameter(torch.zeros(1))

    def forward(
        self, feats: torch.Tensor, text: torch.Tensor, depth: torch.Tensor | None = None
    ) -> dict[str, torch.Tensor]:
        """`depth` (B, V, g, g): the sensor's visible-surface depth per cell, read only by a `residual` head
        (AFFO-60)."""
        b, v, n, _ = feats.shape
        g = self.grid
        if self.residual and depth is None:
            raise ValueError("a residual head needs the sensor depth per cell")
        x = self.drop(self.proj(self.norm(feats)) + self.pos)  # (B, V, N, D)
        x = x.reshape(b * v, g, g, self.dim).permute(0, 3, 1, 2)
        for conv in self.convs:
            x = x + conv(x)
        o = self.out(x).reshape(b, v, N_CELL_OUT, g, g)
        q = self.query(self.text_drop(text))  # (B, Q)
        k = torch.einsum("bvdhw,qd->bvqhw", x.reshape(b, v, self.dim, g, g), self.key.weight)
        sel = torch.einsum("bvqhw,bq->bvhw", k, q) / math.sqrt(q.shape[-1]) + self.sel_bias
        return {
            "score": o[:, :, 0],
            "dir": o[:, :, 1:7],
            "appr": o[:, :, 7:10],
            # metres; the cameras look at things about a metre away. Residual: the sensor's depth plus the output
            "cdepth": (depth if self.residual else 1.0) + o[:, :, 10],
            "offset": torch.sigmoid(o[:, :, 11:13]),  # fraction of the cell, (x, y)
            "conf": o[:, :, 13],
            "sel": sel,
        }


class RegressionHead(nn.Module):
    """The record of the named target from all tokens: `feats` (B, V, g*g, in_dim), `text` (B, text_dim)."""

    def __init__(
        self,
        in_dim: int,
        grid: int,
        text_dim: int,
        dim: int = 256,
        depth: int = 2,
        n_views: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, dim)
        self.pos = nn.Parameter(torch.randn(1, n_views * grid * grid, dim) * 0.02)
        self.text = nn.Linear(text_dim, dim)
        layer = nn.TransformerEncoderLayer(
            dim, 4, 2 * dim, dropout, batch_first=True, norm_first=True, activation="gelu"
        )
        self.enc = nn.TransformerEncoder(layer, depth)
        self.out = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, N_REG_OUT))
        self.register_buffer("point_mean", torch.zeros(3))
        self.register_buffer("point_std", torch.ones(3))

    def forward(self, feats: torch.Tensor, text: torch.Tensor) -> dict[str, torch.Tensor]:
        b = feats.shape[0]
        tokens = self.proj(self.norm(feats.reshape(b, -1, feats.shape[-1]))) + self.pos
        x = self.enc(torch.cat([self.text(text)[:, None], tokens], dim=1))
        o = self.out(x[:, 0])
        return {
            "point": o[:, :3] * self.point_std + self.point_mean,
            "dir": o[:, 3:9],
            "appr": o[:, 9:12],
            "visible": o[:, 12],
            "conf": o[:, 13],
        }


def build_head(name: str, in_dim: int, grid: int, text_dim: int, **kw) -> nn.Module:
    """`regression`, `grid` or `dense` (the last two are `CellHead`s on different grids)."""
    if name == "regression":
        return RegressionHead(in_dim, grid, text_dim, **kw)
    if name in ("grid", "dense"):
        return CellHead(in_dim, grid, text_dim, **kw)
    raise ValueError(f"head must be regression, grid or dense, got {name!r}")
