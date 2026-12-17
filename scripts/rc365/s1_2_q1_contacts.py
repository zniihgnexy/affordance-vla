"""AFFO-53 (Q1 helper, CPU): the contact the evaluation plan pointed at, for every AFFO-20 evaluation episode.

The AFFO-20 episode records hold the gripper trace (every 8 steps, relative to the base) and, at the first event, the
distances to the true and to the moved contact, but not where those contacts were. They are a function of the episode
seed alone (the scene, the plan statistics, the shift drawn from the seed), so this resets each scene exactly as the
evaluation did and asks the same `PlanOracle` for it. No policy, no stepping: one reset per episode. Writes one JSON
line per episode: `contact` (true, base frame, metres), `shift` (moved minus true), `kind`, `category`, `fallback`.

  source envs/server/robocasa365_env.sh
  PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/s1_2_q1_contacts.py --config configs/s1_2/q1.yaml
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from affordance_vla.config import load_config  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))


def contacts_of_cell(task: str, condition: str, indices: list[int], stats: dict, base_seed: int,
                     shift_m: float) -> list[dict]:
    from affordance_vla.sim import rc365_eval as ev
    from affordance_vla.sim.rc365_plan_oracle import PlanOracle
    from affordance_vla.sim.rc365_policy_io import episode_seed

    env, rows = ev.make_env(task, condition), []
    oracle = PlanOracle(stats, task, "moved", shift_m)
    try:
        for index in indices:
            seed = episode_seed(base_seed, task, index)
            obs, _ = env.reset(seed=seed)
            oracle.reset(env, seed, obs)
            event = oracle._event(obs)
            rows.append({"task": task, "condition": condition, "index": index, "seed": seed,
                         "contact": np.round(event.contact, 5).tolist(),
                         "shift": np.round(oracle.shift_vec, 5).tolist(),
                         "kind": event.kind, "category": oracle.category, "fallback": oracle.fallback})
    finally:
        env.close()
    return rows


def worker(job: tuple, stats: dict, base_seed: int, shift_m: float, out: str) -> int:
    task, condition, indices = job
    started = time.time()
    rows = contacts_of_cell(task, condition, indices, stats, base_seed, shift_m)
    with open(Path(out) / f"contacts_{task}_{condition}.jsonl", "w") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in rows)
    print(f"{task} {condition}: {len(rows)} episodes, {time.time() - started:.0f}s", flush=True)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    cfg = cfg["contacts"]
    out = W / cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    stats = json.loads((W / cfg["stats"]).read_text())
    jobs = [(task, cond, list(range(cfg["episodes"]))) for task in cfg["tasks"] for cond in cfg["conditions"]
            if not (out / f"contacts_{task}_{cond}.jsonl").exists()]
    print(f"{len(jobs)} cells, {cfg['workers']} workers -> {out}", flush=True)
    with mp.get_context("spawn").Pool(min(cfg["workers"], max(len(jobs), 1))) as pool:
        pool.starmap(worker, [(j, stats, cfg["base_seed"], cfg["shift_m"], str(out)) for j in jobs])


if __name__ == "__main__":
    main()
