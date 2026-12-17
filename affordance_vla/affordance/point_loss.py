"""Losses of the point head (AFFO-72, S5-3), the point counterpart of `heads/losses.py` (same terms, same weights).

`t` holds per point (B, N): `score` (the label's heat 0..1), `inst` (instance id, -1 = IGNORE, 0 = background, 1 = the
demonstrated / named target, >= 2 other labelled instances), `pad` (a repeated point), `dir6` (B, N, 6), `appr` (B,
N, 3).
Supervision rules as in S2-1: the score is trained on every labelled point (not IGNORE, not a repeat); the instruction's
selection against the named target's heat; closing line and approach only on the named target's points whose heat is at
least `field_min` (template instances have placeholder directions).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

SYM_WEIGHT = (1.0, 1.0, 1.0, 2.0, 2.0, 2.0)  # the off-diagonals of l l^T count twice


def _mean(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return (x * w).sum() / w.sum().clamp(min=1.0)


def masks(t: dict, field_min: float) -> dict[str, torch.Tensor]:
    valid = (t["inst"] != -1) & ~t["pad"]
    named = (t["inst"] == 1) & valid
    return {"valid": valid.float(), "named": named.float(), "field": (named & (t["score"] >= field_min)).float()}


def point_loss(out: dict, t: dict, weights: dict, heat_weight: float, field_min: float):
    """(total, parts) of one batch."""
    m = masks(t, field_min)
    y = t["score"]
    yn = y * m["named"]
    s = F.binary_cross_entropy_with_logits(out["score"], y, reduction="none") * (1 + heat_weight * y)
    sel = F.binary_cross_entropy_with_logits(out["sel"], yn, reduction="none") * (1 + heat_weight * yn)
    logit = out["sel"].masked_fill(m["valid"] == 0, -1e4)
    has = (yn.sum(1) > 1e-3).float()
    ce = -(yn / yn.sum(1, keepdim=True).clamp(min=1e-6) * F.log_softmax(logit, 1)).sum(1)
    w = torch.tensor(SYM_WEIGHT, device=y.device, dtype=y.dtype)
    d = (((out["dir"] - t["dir6"]) ** 2) * w).sum(-1)
    a = 1 - F.cosine_similarity(out["appr"], t["appr"], dim=-1, eps=1e-6)
    parts = {
        "score": _mean(s, m["valid"]),
        "sel": _mean(sel, m["valid"]),
        "sel_ce": (ce * has).sum() / has.sum().clamp(min=1.0),
        "dir": _mean(d, m["field"]),
        "appr": _mean(a, m["field"]),
    }
    total = sum(weights[k] * v for k, v in parts.items())
    return total, {k: float(v.detach()) for k, v in parts.items()}
