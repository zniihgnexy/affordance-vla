"""Route A numerical check (AFFO-20, GPU): on the real base checkpoint, the model with the plan interface gives the
same loss and the same predicted actions as the base model, for the same inputs (the interface starts at zero).

Run inside a queue job (scripts/rc365/run_plan_trial_gpu.sh): the language model needs flash attention, so a GPU.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_lora_launcher as lora  # noqa: E402

from affordance_vla.config import load_config  # noqa: E402
from affordance_vla.heads.rc365_plan_interface import attach_interface  # noqa: E402
from affordance_vla.training.rc365_plan_hooks import install_loader_hook  # noqa: E402

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
REPO = Path(__file__).resolve().parents[1].parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/rc365/plan_obedience/R2.yaml")
    base = "runs/robocasa365_starvla/affo16_base_oft_lora/checkpoints/steps_48000_pytorch_model.pt"
    parser.add_argument("--ckpt", default=str(W / base))
    parser.add_argument("--samples", type=int, default=4)
    args = parser.parse_args()
    from starVLA.dataloader.lerobot_datasets import get_vla_dataset
    from starVLA.model.framework.base_framework import build_framework

    cfg = OmegaConf.create(load_config(REPO / args.config))
    cfg.framework.qwenvl.base_vlm = str(W / "models/Qwen3-VL-4B-Instruct")
    cfg.datasets.vla_data.data_root_dir = W / "data/robocasa365"
    install_loader_hook()
    batch = [get_vla_dataset(data_cfg=cfg.datasets.vla_data, seed=cfg.seed)[i] for i in range(args.samples)]
    model = build_framework(cfg)
    rank, alpha = int(cfg.framework.lora.rank), float(cfg.framework.lora.alpha)
    lora.add_adapters_and_freeze(model, rank, alpha, lora.DEFAULT_PATTERN)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"), strict=False)
    model = model.cuda().eval()
    with torch.no_grad():
        loss0 = model(batch)["action_loss"].item()
        pred0 = model.predict_action(examples=batch)["normalized_actions"]
        attach_interface(model, int(model.config.framework.action_model.action_hidden_dim))
        model.plan_interface.cuda()
        loss1 = model(batch)["action_loss"].item()
        pred1 = model.predict_action(examples=batch)["normalized_actions"]
    worst = np.abs(pred0 - pred1).max()
    print(f"loss base {loss0:.8f} with interface {loss1:.8f}; predicted actions max |diff| {worst:.3e}")
    print("PASS" if loss0 == loss1 and np.array_equal(pred0, pred1) else "FAIL")
    print("plans in the batch:", [bool(np.any(s.get("plan", 0))) for s in batch])


if __name__ == "__main__":
    main()
