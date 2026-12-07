"""How well the evaluation's ground-truth plan matches what the pretrain demonstrations did (AFFO-20; CPU).

Per task and episode: the demonstration is replayed to the event step, the plan oracle (built from the simulator
state at that step and the pretrain statistics) is asked for its contact, and compared with where the gripper really
was. The statistics come from the same pretrain demonstrations, so this is a check of the construction (frames,
offsets, target choice), not a held-out test. Also the angle between the oracle's directions and the demonstrated ones.

  source envs/server/robocasa365_env.sh
  PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/check_plan_oracle.py [--episodes 15]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from affordance_vla.plan.rc365_plan import SLICES, plan_contact
from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.rc365_plan_oracle import PlanOracle
from affordance_vla.training.rc365_plan_data import load_episode_plan

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
TASKS = ("CoffeeSetupMug", "PickPlaceCounterToCabinet", "PickPlaceCounterToStove", "PickPlaceSinkToCounter",
         "OpenDrawer", "OpenCabinet", "TurnOffStove", "TurnOnSinkFaucet")


def observation(state: np.ndarray) -> dict:
    return {"state.base_position": state[0:3], "state.base_rotation": state[3:7],
            "state.end_effector_position_relative": state[7:10]}


def angle(a: np.ndarray, b: np.ndarray, line: bool = False) -> float | None:
    if not (np.linalg.norm(a) and np.linalg.norm(b)):
        return None
    cos = float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(abs(cos) if line else cos, -1, 1))))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=15)
    parser.add_argument("--tasks", nargs="+", default=list(TASKS))
    parser.add_argument("--stats", default="runs/rc365_plan/plan_stats_v2.json")
    parser.add_argument("--table", default="runs/rc365_plan/plans_v2")
    parser.add_argument("--out", default="runs/rc365_plan/oracle_check_v2.json")
    args = parser.parse_args()
    stats = json.loads((W / args.stats).read_text())
    report = {}
    for task in args.tasks:
        ds = rc.dataset_dir(W / "data/robocasa365", task, "pretrain")
        env = rc.make_env(ds)
        oracle, rows = PlanOracle(stats, task), []
        files = sorted((W / args.table / task).glob("episode_*.npz"))[: args.episodes]
        for file in files:
            ep = int(file.stem.split("_")[1])
            plan = load_episode_plan(W / args.table, task, ep)
            frame = pd.read_parquet(ds / f"data/chunk-000/episode_{ep:06d}.parquet", columns=["observation.state"])
            states = np.stack(frame["observation.state"].values)
            episode = rc.load_episode(ds, ep)
            rc.reset_to_episode(env, episode)
            rc.set_state(env, episode["states"][0])
            oracle.reset(env, ep, observation(states[0]))
            rc.set_state(env, episode["states"][plan.event_step])
            made = oracle.plan(observation(states[plan.event_step]))
            contact = plan_contact(made, states[plan.event_step, 7:10])
            row = {"error_cm": 100 * float(np.linalg.norm(contact - plan.event.contact)), "fallback": oracle.fallback}
            for name, line in (("approach", False), ("closing", True), ("motion", False), ("turn", False)):
                row[name] = angle(made[SLICES[name]], getattr(plan.event, name), line)
            rows.append(row)
        env.close()
        err = np.array([r["error_cm"] for r in rows])
        report[task] = {"episodes": len(rows), "error_cm_median": float(np.median(err)),
                        "error_cm_p90": float(np.percentile(err, 90)), "within_3cm": float(np.mean(err <= 3)),
                        "fallback": int(sum(r["fallback"] for r in rows)),
                        **{f"{k}_deg_median": float(np.median([r[k] for r in rows if r[k] is not None] or [np.nan]))
                           for k in ("approach", "closing", "motion", "turn")}}
        print(task, {k: round(v, 2) if isinstance(v, float) else v for k, v in report[task].items()}, flush=True)
    (W / args.out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
