"""Train one point head on the cache: AdamW, one-cycle schedule, the epoch with the lowest validation loss is kept
(AFFO-72, S5-3; the S2-1 recipe of `heads/train.py` on point sets)."""

from __future__ import annotations

import copy
import math

import numpy as np
import torch

from affordance_vla.affordance.point_data import PointData
from affordance_vla.affordance.point_head import PointHead, count_parameters
from affordance_vla.affordance.point_loss import point_loss

EVAL_BATCH = 16


def build_model(cfg: dict, text_dim: int, vlm: bool, vlm_dim: int) -> PointHead:
    m = cfg["model"]
    return PointHead(
        text_dim,
        vlm_dim if vlm else 0,
        m["width"],
        m["feat_proj"],
        m["text_proj"],
        m["dropout"],
        m["k"],
        tuple(m["centres"]),
    )


def run_model(model: PointHead, b: dict, vlm: bool) -> dict:
    with torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=b["xyz"].is_cuda
    ):  # cdist stays in float32 (autocast rule)
        out = model(b["xyz"], b["attr"], b["vlm"] if vlm else None, b["text"])
    return {k: v.float() for k, v in out.items()}


def val_loss(model, data: PointData, idx, device, cfg: dict, vlm: bool) -> dict[str, float]:
    t = cfg["train"]
    model.eval()
    sums: dict[str, float] = {}
    with torch.no_grad():
        for k in range(0, len(idx), EVAL_BATCH):
            part = idx[k : k + EVAL_BATCH]
            b = data.batch(part, device, vlm)
            _, parts = point_loss(run_model(model, b, vlm), b, t["loss"], t["heat_weight"], t["field_min"])
            for name, v in parts.items():
                sums[name] = sums.get(name, 0.0) + v * len(part)
    mean = {k: v / max(len(idx), 1) for k, v in sums.items()}
    return mean | {"total": sum(t["loss"][k] * v for k, v in mean.items())}


def fit(data: PointData, train_idx, val_idx, cfg: dict, vlm: bool, seed: int, device: str, log=print):
    """(best model, history)."""
    t = cfg["train"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_model(cfg, data.text.shape[-1], vlm, cfg["features"]["dim"]).to(device)
    log(f"parameters {count_parameters(model)}")
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    bs = t["batch_size"]
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, t["lr"], total_steps=t["epochs"] * math.ceil(len(train_idx) / bs), pct_start=0.1
    )
    best, best_state, history = float("inf"), None, []
    for epoch in range(t["epochs"]):
        model.train()
        order = rng.permutation(np.asarray(train_idx))
        running: dict[str, float] = {}
        for k in range(0, len(order), bs):
            part = order[k : k + bs]
            b = data.batch(part, device, vlm, t["augment"], rng)
            loss, parts = point_loss(run_model(model, b, vlm), b, t["loss"], t["heat_weight"], t["field_min"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            for name, v in parts.items():
                running[name] = running.get(name, 0.0) + v * len(part)
        v = val_loss(model, data, np.asarray(val_idx), device, cfg, vlm)
        history.append(
            {
                "epoch": epoch,
                "val": v["total"],
                **{f"val_{k}": x for k, x in v.items()},
                **{f"train_{k}": x / len(order) for k, x in running.items()},
            }
        )
        if v["total"] < best:
            best, best_state = v["total"], copy.deepcopy(model.state_dict())
        log(
            f"epoch {epoch}: val {v['total']:.4f} (best {best:.4f}) "
            + " ".join(f"{k} {x / len(order):.3f}/{v[k]:.3f}" for k, x in running.items())
        )
    model.load_state_dict(best_state)
    return model.eval(), history
