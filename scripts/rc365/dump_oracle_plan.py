"""Byte-level fingerprint of the plan oracle (AFFO-45 merge check; CPU).

Builds the oracle plan at the event step of a few OpenDrawer pretrain episodes (as check_plan_oracle.py does) and
writes the plan vectors plus the body and joint the oracle picked, so two checkouts can be compared with `cmp`.

  source envs/server/project_env.sh rc365
  "$RC365_PYTHON" scripts/rc365/dump_oracle_plan.py --out $W/runs/rc365_ring_drawer/merge_check/after
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.rc365_plan_oracle import PlanOracle
from affordance_vla.training.rc365_plan_data import load_episode_plan

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))


def observation(state: np.ndarray) -> dict:
    return {"state.base_position": state[0:3], "state.base_rotation": state[3:7],
            "state.end_effector_position_relative": state[7:10]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", default="OpenDrawer")
    parser.add_argument("--episodes", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--stats", default="runs/rc365_plan/plan_stats_v2.json")
    parser.add_argument("--table", default="runs/rc365_plan/plans_v2")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stats = json.loads((W / args.stats).read_text())
    ds = rc.dataset_dir(W / "data/robocasa365", args.task, "pretrain")
    env = rc.make_env(ds)
    oracle = PlanOracle(stats, args.task)
    info = {}
    for ep in args.episodes:
        plan = load_episode_plan(W / args.table, args.task, ep)
        frame = pd.read_parquet(ds / f"data/chunk-000/episode_{ep:06d}.parquet", columns=["observation.state"])
        states = np.stack(frame["observation.state"].values)
        episode = rc.load_episode(ds, ep)
        rc.reset_to_episode(env, episode)
        rc.set_state(env, episode["states"][0])
        oracle.reset(env, ep, observation(states[0]))
        rc.set_state(env, episode["states"][plan.event_step])
        made = oracle.plan(observation(states[plan.event_step]))
        np.save(out / f"plan_{ep:04d}.npy", np.asarray(made, dtype=np.float64))
        info[ep] = {"event_step": int(plan.event_step), "body": int(oracle.body), "joint": int(oracle.joint),
                    "fallback": bool(oracle.fallback)}
    env.close()
    (out / "picked.json").write_text(json.dumps(info, indent=1, sort_keys=True))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
