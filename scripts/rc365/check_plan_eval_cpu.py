"""CPU smoke test of the plan-following evaluation without a policy server (AFFO-20): a zero-action policy.

Runs two short episodes of each given task under both plan rules and both ways of giving the plan, checks that the
oracle, the example (plan vector or drawn images) and the state recorder work, and prints what is in the records.

  source envs/server/robocasa365_env.sh
  PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/check_plan_eval_cpu.py \
      --tasks OpenDrawer TurnOffStove
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np

from affordance_vla.plan.rc365_plan import PLAN_DIM
from affordance_vla.sim import rc365_eval as ev

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tasks", nargs="+", default=["OpenDrawer"])
    parser.add_argument("--stats", default="runs/rc365_plan/plan_stats_v2.json")
    parser.add_argument("--state-dir", type=Path, help="keep the recorded states here (default: a temporary folder)")
    args = parser.parse_args()
    stats = json.loads((W / args.stats).read_text())
    seen = []

    def policy(example: dict) -> np.ndarray:
        seen.append({"keys": sorted(example), "plan": None if "plan" not in example else np.asarray(example["plan"])})
        return np.zeros((16, 12), dtype=np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        states_root = args.state_dir or Path(tmp) / "states"
        for task in args.tasks:
            for mode, given in (("A", "true"), ("A", "moved"), ("D", "true")):
                out = Path(tmp) / f"{task}_{mode}_{given}.jsonl"
                settings = {"stats": stats, "mode": mode, "given": given, "shift_m": 0.10}
                rows = ev.run_cell(task, "A", [0, 1], policy, 1234, 8, out, horizon=24, plan_settings=settings,
                                   record_states=1, state_dir=states_root)
                plan = rows[0]["plan"]
                shown = {k: plan[k] for k in ("kind", "fallback", "shift", "first_event", "event_step")}
                print(task, mode, given, shown)
                if mode == "A":
                    vector = seen[-1]["plan"]
                    assert vector.shape == (PLAN_DIM,) and np.isfinite(vector).all()
        files = sorted(p.relative_to(states_root).as_posix() for p in states_root.rglob("*"))
        print("state files:", [f for f in files if f.endswith((".gz", ".npz", ".json", ".npy"))][:6])
        first = next(states_root.glob("*/states.npz"))
        print("states", np.load(first)["states"].shape)


if __name__ == "__main__":
    main()
