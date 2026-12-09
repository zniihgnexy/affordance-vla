"""Losses of the heads and the differentiable cell -> 3D point step they share. Supervision masks come from
`targets.py`."""

from __future__ import annotations

import torch
import torch.nn.functional as F

HIT_M = 0.03  # a cell's (or a record's) contact counts as a hit for the confidence target within this
HEAT_WEIGHT = 9.0  # score loss weight 1 + HEAT_WEIGHT * target: the blobs are small next to the background
FIELD_MIN = 0.10  # direction, approach, depth and offset are trained where the target heat is above this
CONF_MIN = 0.30  # the confidence is trained near the peaks, where the decoder reads it


def cell_points(
    K: torch.Tensor, T: torch.Tensor, patch: int, offset_frac: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    """Base-frame points (B, V, g, g, 3) of cells: pixel = cell corner + offset x patch, depth z along the optical axis.
    K (B, V, 3, 3), T (B, V, 4, 4), offset_frac (B, V, 2, g, g), z (B, V, g, g)."""
    g = z.shape[-1]
    rows = torch.arange(g, device=z.device, dtype=z.dtype).view(1, 1, g, 1)
    cols = torch.arange(g, device=z.device, dtype=z.dtype).view(1, 1, 1, g)
    u = (cols + offset_frac[:, :, 0]) * patch
    v = (rows + offset_frac[:, :, 1]) * patch
    fx, fy = K[..., 0, 0, None, None], K[..., 1, 1, None, None]
    cx, cy = K[..., 0, 2, None, None], K[..., 1, 2, None, None]
    cam = torch.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], dim=-1)  # (B, V, g, g, 3)
    return torch.einsum("bvij,bvhwj->bvhwi", T[..., :3, :3], cam) + T[..., None, None, :3, 3]


def _mean(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (x * w).sum() / w.sum().clamp(min=1.0)


def _sym6_matrix_loss(pred6: torch.Tensor, target6: torch.Tensor) -> torch.Tensor:
    """Squared error of the symmetric matrices (the three off-diagonals count twice), per cell."""
    w = torch.tensor([1, 1, 1, 2, 2, 2], dtype=pred6.dtype, device=pred6.device).view(*([1] * (pred6.dim() - 1)), 6)
    return ((pred6 - target6) ** 2 * w).sum(-1)


def _selection_terms(out: dict, t: dict):
    """The instruction's selection loss terms: per-cell BCE against the named target's heat, and a softmax over
    every valid cell of both views against the normalised named heat (which cell the instruction picks)."""
    valid, yn = t["valid"].float(), t["named"]
    sel = F.binary_cross_entropy_with_logits(out["sel"], yn, reduction="none") * (1 + HEAT_WEIGHT * yn)
    flat_logit = out["sel"].masked_fill(valid == 0, -1e4).flatten(1)
    flat_t = (yn * valid).flatten(1)
    has = flat_t.sum(1) > 1e-3
    ce = -(flat_t / flat_t.sum(1, keepdim=True).clamp(min=1e-6) * F.log_softmax(flat_logit, 1)).sum(1)
    return sel, ce, has


def selection_loss(out: dict, t: dict, weights: dict) -> torch.Tensor:
    sel, ce, has = _selection_terms(out, t)
    return weights["sel"] * _mean(sel, t["valid"].float()) + weights["sel_ce"] * (ce * has).sum() / has.sum().clamp(
        min=1
    )


def cell_loss(out: dict, t: dict, patch: int, weights: dict) -> tuple[torch.Tensor, dict[str, float]]:
    """Total loss of a `CellHead` batch and its parts. `t` holds (B, V, g, g) `score`, `named`, `valid`, `field_ok`,
    `cdepth`, `K`, `T` and (B, V, C, g, g) `offset`, `dir3d`, `appr3d` (offset in pixels)."""
    valid = t["valid"].float()
    y = t["score"]
    # the contact position (offset, depth) is supervised for every labelled target whose depth is plausible
    near = (y > FIELD_MIN).float() * valid * ((t["cdepth"] > 0.2) & (t["cdepth"] < 3.5)).float()
    full = near * t["field_ok"].float() * y  # direction and approach only where the demonstrated target owns the cell
    pos_w = near * y
    s = F.binary_cross_entropy_with_logits(out["score"], y, reduction="none") * (1 + HEAT_WEIGHT * y)
    sel, ce, has = _selection_terms(out, t)
    d = _sym6_matrix_loss(out["dir"].movedim(2, -1), t["dir3d"].movedim(2, -1))
    a = 1 - F.cosine_similarity(out["appr"], t["appr3d"], dim=2, eps=1e-6)
    z = F.smooth_l1_loss((out["cdepth"] - t["cdepth"]) / 0.05, torch.zeros_like(out["cdepth"]), reduction="none")
    o = (out["offset"] - t["offset"] / patch).abs().sum(2)
    p_hat = cell_points(t["K"], t["T"], patch, out["offset"], out["cdepth"])
    p_lab = cell_points(t["K"], t["T"], patch, t["offset"] / patch, t["cdepth"])
    hit = ((p_hat - p_lab).norm(dim=-1) <= HIT_M).float().detach()
    conf_w = (y >= CONF_MIN).float() * valid
    c = F.binary_cross_entropy_with_logits(out["conf"], hit, reduction="none")
    parts = {
        "score": _mean(s, valid),
        "sel": _mean(sel, valid),
        "sel_ce": (ce * has).sum() / has.sum().clamp(min=1),
        "dir": _mean(d, full),
        "appr": _mean(a, full),
        "cdepth": _mean(z, pos_w),
        "offset": _mean(o, pos_w),
        "conf": _mean(c, conf_w),
    }
    total = sum(weights[k] * v for k, v in parts.items())
    return total, {k: float(v.detach()) for k, v in parts.items()}


def regression_loss(out: dict, t: dict, weights: dict) -> tuple[torch.Tensor, dict[str, float]]:
    """Loss of a `RegressionHead` batch. `t`: `point` (B, 3), `closing6` (B, 6), `approach` (B, 3), `visible` (B,)."""
    pt = F.smooth_l1_loss((out["point"] - t["point"]) / 0.05, torch.zeros_like(out["point"]))
    d = _sym6_matrix_loss(out["dir"], t["closing6"]).mean()
    a = (1 - F.cosine_similarity(out["appr"], t["approach"], dim=1, eps=1e-6)).mean()
    vis = F.binary_cross_entropy_with_logits(out["visible"], t["visible"])
    hit = ((out["point"] - t["point"]).norm(dim=-1) <= HIT_M).float().detach()
    c = F.binary_cross_entropy_with_logits(out["conf"], hit)
    parts = {"point": pt, "dir": d, "appr": a, "visible": vis, "conf": c}
    total = sum(weights[k] * v for k, v in parts.items())
    return total, {k: float(v.detach()) for k, v in parts.items()}
