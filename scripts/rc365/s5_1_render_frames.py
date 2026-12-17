"""K-Pred, step 1 (CPU, software rendering): the two third-person views at the start of every episode of S5-1's cells (AFFO-66).

As `s3_2_render_frames.py`, for S4-0's scenes: every (cell, index) of `configs/rc365/s5_1/eval.yaml`'s K-Pred group is reset exactly
as the evaluation client does (`VariantEnv`, `episode_seed(base_seed, task, index)`), and what the map head saw in S2-1 is
rendered: both agent-view cameras at 224 px (RGB, metric depth, geom ids; `rc365_afford_labels.camera_in_base`), the base body's
pose, the observation's base pose, the instruction, a hash of the pixels, and the category-level truth for scoring only (the true
contact point on the handle, in the world and in the observation frame; never given to the map). One `<cell>_<seed>.npz` per
episode under `<run>/frames/`.

  source envs/server/robocasa365_env.sh
  PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/s5_1_render_frames.py --cells M_seen M_tall_thin
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np

from affordance_vla.affordance import category as cat
from affordance_vla.config import load_config
from affordance_vla.plan.rc365_map_plan import q7_pose
from affordance_vla.sim.rc365_afford_labels import base_pose
from affordance_vla.sim.rc365_map_frames import pixel_hash, render_views
from affordance_vla.sim.rc365_plan_feed_cat import CategoryOracle
from affordance_vla.sim.rc365_plan_oracle import inner_env
from affordance_vla.sim.rc365_policy_io import LANGUAGE_KEY, episode_seed
from affordance_vla.sim.rc365_variants import VariantEnv, load_variants

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))


def episode_frames(venv, task: str, seed: int, models: dict) -> dict:
    obs, _ = venv.reset(seed=seed)
    inner = inner_env(venv)
    oracle = CategoryOracle(models, task)
    oracle.reset(venv, seed, obs)
    event = oracle._event(obs)
    rotation, position = base_pose(inner)
    pose = q7_pose(obs)
    views = render_views(inner)
    return {**views, "s21_R": rotation, "s21_t": position, "q7_R": pose.R, "q7_t": pose.t,
            "gt_contact_world": np.asarray(oracle.start["point_world"], float),
            "gt_centre_world": np.asarray(oracle.start["centre_world"], float),
            "gt_contact_q7": np.asarray(oracle.point_now, float), "gt_kind": event.kind, "gt_plan": oracle.plan(obs),
            "gripper_rel": np.asarray(obs["state.end_effector_position_relative"], float),
            "lang": str(obs[LANGUAGE_KEY]), "frame_sha": pixel_hash(views["rgb"]), "task": task, "seed": seed}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/rc365/s5_1/eval.yaml")
    ap.add_argument("--cells", nargs="+", required=True)
    ap.add_argument("--out", default="runs/rc365_category/s5_1_v1/kpred")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, help="default: episodes of the config")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config)
    cond = load_config(REPO / cfg["conditions"])
    models = {k: cat.load_model(W / cfg["models"] / f"{k}.npz") for k in ("mug_handle", "drawer_handle")}
    out = W / args.out / "frames"
    out.mkdir(parents=True, exist_ok=True)
    for variant in load_variants(REPO / cfg["conditions"], args.cells):
        venv = VariantEnv(variant)
        try:
            for index in range(args.start, args.stop or cfg["episodes"]):
                seed = episode_seed(cond["base_seed"], variant.task, index)
                target = out / f"{variant.label}_{seed}.npz"
                if target.exists():
                    continue
                np.savez_compressed(target, index=index, **episode_frames(venv, variant.task, seed, models))
                print(variant.label, index, seed, flush=True)
        finally:
            venv.close()


if __name__ == "__main__":
    main()
