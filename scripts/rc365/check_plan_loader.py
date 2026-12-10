"""CPU check of the AFFO-20 training loader (no GPU): build the stock starVLA dataset of a run config with the plan hook
installed, draw samples, and report what the plan did (counts per kind, share of masked entries, drawn images saved).

  PYTHONPATH=$W/repos/starVLA_rc365:. /data/xinyizheng/envs/starvla/bin/python scripts/rc365/check_plan_loader.py \
      --config configs/rc365/plan_obedience/R2.yaml --samples 200 --out runs/rc365_plan/loader_check_R2
"""
from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from affordance_vla.config import load_config
from affordance_vla.training.rc365_plan_hooks import install_loader_hook

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/rc365/plan_obedience/R2.yaml")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--out", default="runs/rc365_plan/loader_check")
    args = parser.parse_args()
    from starVLA.dataloader.lerobot_datasets import get_vla_dataset

    cfg = OmegaConf.create(load_config(REPO / args.config))
    data_cfg = cfg.datasets.vla_data
    data_cfg.data_root_dir = W / "data/robocasa365"
    install_loader_hook()
    dataset = get_vla_dataset(data_cfg=data_cfg, seed=cfg.seed)
    kinds, masked, saved = Counter(), [], 0
    out = W / args.out
    out.mkdir(parents=True, exist_ok=True)
    for index in range(args.samples):
        sample = dataset[index]
        kind = sample.get("plan_kind", "stock")
        kinds[kind] += 1
        if "action_mask" in sample:
            masked.append(1.0 - float(np.mean(sample["action_mask"])))
        if kind in ("shift", "other", "demo") and saved < 8:
            for k, image in enumerate(sample["image"][:2]):
                image.save(out / f"sample{index:04d}_{kind}_cam{k}.png")
            saved += 1
    print("sample kinds:", dict(kinds))
    print("mean share of masked loss entries:", round(float(np.mean(masked)), 4) if masked else "no mask")
    print("action shape", sample["action"].shape, sample["action"].dtype, "plan", np.shape(sample.get("plan")))
    print("images in", out)


if __name__ == "__main__":
    main()
