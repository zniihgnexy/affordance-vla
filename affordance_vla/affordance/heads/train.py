"""Train one head on a frame cache: AdamW, cosine schedule, the epoch with the lowest validation loss is kept."""

from __future__ import annotations

import copy
import math

import numpy as np
import torch

from affordance_vla.affordance.heads.data import HeadData
from affordance_vla.affordance.heads.layers import build_head
from affordance_vla.affordance.heads.losses import cell_loss, regression_loss


def head_loss(head, model, feats, text, t, data: HeadData, weights: dict):
    out = model(feats, text)
    if head == "regression":
        return regression_loss(out, t, weights), out
    return cell_loss(out, t, data.patch, weights), out


def _epoch_loss(head, model, data, idx, device, weights, batch_size) -> float:
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for k in range(0, len(idx), batch_size):
            part = idx[k : k + batch_size]
            feats, text, t = data.batch(part, device)
            (loss, _), _ = head_loss(head, model, feats, text, t, data, weights)
            total += float(loss) * len(part)
            n += len(part)
    return total / max(n, 1)


def fit(head: str, data: HeadData, train_idx, val_idx, cfg: dict, seed: int, device: str, log=print):
    """(best model, history). `cfg`: `model` (head kwargs), `epochs`, `batch_size`, `lr`, `weight_decay`, `loss`
    (weights)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    in_dim = data.feats.shape[-1]
    model = build_head(head, in_dim, data.grid, data.text.shape[-1], **cfg.get("model", {})).to(device)
    if head == "regression":  # the point is regressed in standardised coordinates
        pts = np.asarray(data.named["point"][np.asarray(train_idx)], np.float32)
        model.point_mean.copy_(torch.from_numpy(pts.mean(0)))
        model.point_std.copy_(torch.from_numpy(pts.std(0) + 1e-3))
    weights = cfg["loss"][head]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    bs, epochs = cfg["batch_size"], cfg["epochs"]
    steps = epochs * math.ceil(len(train_idx) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=steps, pct_start=0.1)
    best, best_state, history = float("inf"), None, []
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(np.asarray(train_idx))
        running = {}
        for k in range(0, len(order), bs):
            feats, text, t = data.batch(order[k : k + bs], device)
            (loss, parts), _ = head_loss(head, model, feats, text, t, data, weights)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            for name, v in parts.items():
                running[name] = running.get(name, 0.0) + v * len(order[k : k + bs])
        val = _epoch_loss(head, model, data, np.asarray(val_idx), device, weights, bs)
        row = {"epoch": epoch, "val": val} | {f"train_{k}": v / len(order) for k, v in running.items()}
        history.append(row)
        if val < best:
            best, best_state = val, copy.deepcopy(model.state_dict())
        if epoch % 5 == 0 or epoch == epochs - 1:
            log(
                f"{head} seed {seed} epoch {epoch}: val {val:.4f} (best {best:.4f}) "
                + " ".join(f"{k} {v / len(order):.3f}" for k, v in running.items())
            )
    model.load_state_dict(best_state)
    return model.eval(), history


def predict_all(model, head: str, data: HeadData, device: str, batch_size: int = 64) -> dict[str, np.ndarray]:
    """The raw outputs of every frame of the cache (float16), stacked over frames."""
    chunks: dict[str, list[np.ndarray]] = {}
    model.eval()
    with torch.no_grad():
        for k in range(0, len(data), batch_size):
            idx = np.arange(k, min(len(data), k + batch_size))
            feats, text, _ = data.batch(idx, device)
            for name, v in model(feats, text).items():
                chunks.setdefault(name, []).append(v.float().cpu().numpy())
    return {k: np.concatenate(v).astype(np.float16 if k != "point" else np.float32) for k, v in chunks.items()}
