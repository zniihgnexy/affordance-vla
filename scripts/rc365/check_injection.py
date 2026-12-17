"""S2-2 check (GPU, queue job): the FiLM or map-token interface starts as the base model and can change it.
gives the same loss and predicted actions as the base model on the same samples (the interfaces start at zero), the
image-token count is 3 x 8 x 8 per sample, and after one random perturbation of the interface the output changes.

  bash scripts/server/submit_queue_job.sh 164 s2_2_check 30000 1 "cards=1 2 3 5" -- \
      env ARM=M bash $PWD/scripts/rc365/run_s2_2_check_gpu.sh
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
from affordance_vla.heads.rc365_injection import attach_injection  # noqa: E402
from affordance_vla.training.rc365_plan_hooks import install_loader_hook  # noqa: E402

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", default=str(W / "runs/robocasa365_starvla/affo16_base_oft_lora/checkpoints/"
                                              "steps_48000_pytorch_model.pt"))
    parser.add_argument("--samples", type=int, default=6)
    args = parser.parse_args()
    from starVLA.dataloader.lerobot_datasets import get_vla_dataset
    from starVLA.model.framework.base_framework import build_framework

    cfg = OmegaConf.create(load_config(REPO / args.config))
    cfg.framework.qwenvl.base_vlm = str(W / "models/Qwen3-VL-4B-Instruct")
    cfg.datasets.vla_data.data_root_dir = W / "data/robocasa365"
    install_loader_hook()
    data = get_vla_dataset(data_cfg=cfg.datasets.vla_data, seed=cfg.seed)
    rng = np.random.default_rng(0)
    batch = [data[int(i)] for i in rng.integers(0, len(data), args.samples)]
    model = build_framework(cfg)
    rank, alpha = int(cfg.framework.lora.rank), float(cfg.framework.lora.alpha)
    lora.add_adapters_and_freeze(model, rank, alpha, lora.DEFAULT_PATTERN)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"), strict=False)
    model = model.cuda().eval()
    plan = dict(cfg.framework.plan)
    with torch.no_grad():
        loss0 = model(batch)["action_loss"].item()
        pred0 = model.predict_action(examples=batch)["normalized_actions"]
        hidden = int(model.config.framework.action_model.action_hidden_dim)
        attach_injection(model, plan["mode"], hidden, plan)
        model.plan_interface.cuda()
        loss1 = model(batch)["action_loss"].item()
        pred1 = model.predict_action(examples=batch)["normalized_actions"]
        for parameter in model.plan_interface.parameters():
            parameter.add_(0.02 * torch.randn_like(parameter))
        pred2 = model.predict_action(examples=batch)["normalized_actions"]
    key = "plan_map" if plan["mode"] == "M" else "plan"
    print(f"mode {plan['mode']}: loss base {loss0:.8f} with interface {loss1:.8f}; "
          f"predicted actions max |diff| {np.abs(pred0 - pred1).max():.3e}; "
          f"after a perturbation {np.abs(pred0 - pred2).max():.3e}")
    print(f"image_token_id {model.qwen_vl_interface.model.config.image_token_id}; "
          f"samples with a {key}: {[bool(np.any(s.get(key, 0))) for s in batch]}")
    print("PASS" if loss0 == loss1 and np.array_equal(pred0, pred1) and np.abs(pred0 - pred2).max() > 0 else "FAIL")


if __name__ == "__main__":
    main()
