"""Pose of a RoboCasa365 camera in the robot base frame (AFFO-20, route D): the agent-view cameras are mounted on the
robot, so one pose serves every frame of every episode. Computed in three episodes (different kitchens) as a check.

  source envs/server/robocasa365_env.sh
  PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/camera_in_base.py
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from affordance_vla.plan.rc365_plan import quat_to_mat
from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.rc365_project import camera_from

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
TASKS = ("OpenDrawer", "CoffeeSetupMug", "TurnOffStove")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--camera", default="robot0_agentview_left")
    parser.add_argument("--episodes", type=int, nargs="+", default=[0, 7])
    parser.add_argument("--out", default="runs/rc365_plan/camera_base.json")
    args = parser.parse_args()
    found = []
    for task in TASKS:
        ds = rc.dataset_dir(W / "data/robocasa365", task, "pretrain")
        env = rc.make_env(ds)
        for ep in args.episodes:
            episode = rc.load_episode(ds, ep)
            rc.reset_to_episode(env, episode)
            rc.set_state(env, episode["states"][0])
            state = pd.read_parquet(ds / f"data/chunk-000/episode_{ep:06d}.parquet", columns=["observation.state"])
            base = np.asarray(state["observation.state"].iloc[0])
            cam = camera_from(env, args.camera, 256)
            to_base = quat_to_mat(base[3:7]).T
            found.append({"task": task, "episode": ep, "pos": (to_base @ (cam["pos"] - base[:3])).tolist(),
                          "rot": (to_base @ cam["rot"]).tolist(), "focal": float(cam["focal"]), "size": 256})
        env.close()
    spread = np.ptp(np.array([f["pos"] for f in found]), axis=0)
    print("camera position in the base frame, spread over episodes (m):", spread.round(4))
    print(found[0])
    (W / args.out).write_text(json.dumps({"camera": args.camera, "pose": found[0], "all": found}, indent=1))


if __name__ == "__main__":
    main()
