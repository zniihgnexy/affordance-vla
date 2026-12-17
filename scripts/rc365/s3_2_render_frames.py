"""S3-2 closed loop, step 1 (CPU, software rendering): the two third-person views at the start of every episode.

For every (task, episode) of the closed-loop grid (`configs/rc365/s3_2/closed_loop_pred.yaml`: the seeds of AFFO-20's
`plan_eval_A`), reset the environment exactly as the evaluation client does and render what the map heads saw in S2-1:
the two agent-view cameras at 224 px (RGB, metric depth, geom ids) with `rc365_afford_labels.camera_in_base` (the heads'
frame, S2_1_FRAME), plus the base body's pose (S2_1 frame -> world), the observation's base pose (the policy's frame ->
world), the instruction, a hash of the pixels and the oracle's truth for scoring (its contact and plan, never given
to the map). One `<task>_<seed>.npz` per episode under `<out>/frames/`.

  source envs/server/robocasa365_env.sh
  PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/s3_2_render_frames.py --config \
      configs/rc365/s3_2/closed_loop_pred.yaml
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from affordance_vla.config import load_config, resolved
from affordance_vla.plan.rc365_map_plan import q7_pose
from affordance_vla.sim.rc365_afford_labels import base_pose
from affordance_vla.sim.rc365_eval import make_env
from affordance_vla.sim.rc365_map_frames import pixel_hash, render_views
from affordance_vla.sim.rc365_plan_oracle import PlanOracle, inner_env
from affordance_vla.sim.rc365_policy_io import LANGUAGE_KEY, episode_seed

REPO = Path(__file__).resolve().parents[2]


def episode_frames(env, task: str, seed: int, stats: dict) -> dict:
    obs, _ = env.reset(seed=seed)
    inner = inner_env(env)
    oracle = PlanOracle(stats, task, "true")
    oracle.reset(env, seed, obs)
    event = oracle._event(obs)  # also sets the oracle's world contact
    rotation, position = base_pose(inner)
    pose = q7_pose(obs)
    views = render_views(inner)
    return {
        **views,
        "s21_R": rotation,
        "s21_t": position,
        "q7_R": pose.R,
        "q7_t": pose.t,
        "gt_contact_world": np.asarray(oracle._world, float),
        "gt_contact_q7": np.asarray(event.contact, float),
        "gt_kind": event.kind,
        "gt_plan": oracle.plan(obs),
        "gripper_rel": np.asarray(obs["state.end_effector_position_relative"], float),
        "lang": str(obs[LANGUAGE_KEY]),
        "frame_sha": pixel_hash(views["rgb"]),
        "task": task,
        "seed": seed,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", default="runs/affordance_module/s3_2_end_to_end_v1")
    ap.add_argument("--tasks", nargs="*")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    out = work / args.out / "frames"
    out.mkdir(parents=True, exist_ok=True)
    (work / args.out / "frames_config.json").write_text(
        json.dumps(resolved(cfg, args.config, args.set, REPO), indent=1)
    )
    stats = json.loads((work / cfg["plan"]["stats"]).read_text())
    for task in args.tasks or cfg["tasks"]:
        env = make_env(task, "A")
        try:
            for index in range(cfg.get("first_episode", 0), cfg["episodes"]):
                seed = episode_seed(cfg["base_seed"], task, index)
                target = out / f"{task}_{seed}.npz"
                if target.exists():
                    continue
                np.savez_compressed(target, index=index, **episode_frames(env, task, seed, stats))
                print(task, index, seed, flush=True)
        finally:
            env.close()


if __name__ == "__main__":
    main()
