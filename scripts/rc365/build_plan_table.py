"""Per-step plans of the human PRETRAIN demonstrations of the eight RoboCasa365 tasks (AFFO-20; CPU only).

Reads the extraction records (`runs/rc365_labels/extract_v1`, `runs/rc365_plan/extract_picks_v1`) and the lerobot
episodes of the pretrain split; writes one npz per labelled episode and `summary.json` (counts per task) under
`$W/runs/rc365_plan/<out>`. Target-split records are never read (the held-out instances stay unseen).

  /data/xinyizheng/envs/starvla/bin/python scripts/rc365/build_plan_table.py [--out plans_v2]

AFFO-55 (off by default): `--split target --sources <extract dirs> --tasks T1 T2 --out plans_target_v1` builds the
table of the held-out target-split demonstrations (never trained on) for the open-loop gain of S2-2.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from affordance_vla.plan.rc365_plan import episode_plans
from affordance_vla.plan.rc365_plan_events import event_from_result

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
# earlier sources win for an episode that is in two: the faucet records of AFFO-20 hold the on/off joint
SOURCES = ("runs/rc365_plan/extract_faucet_v2", "runs/rc365_labels/extract_v1", "runs/rc365_plan/extract_picks_v1")
HUMAN = "v1.0/pretrain/atomic/{task}/20250819/lerobot"


def human_dir(task: str, split: str) -> str:
    """Relative lerobot folder of the human demonstrations of `task` in `split`."""
    if split == "pretrain":
        return HUMAN.format(task=task)
    hit = sorted((W / "data/robocasa365").glob(f"v1.0/{split}/atomic/{task}/*/lerobot"))[-1]
    return str(hit.relative_to(W / "data/robocasa365"))


def read_episode(task: str, episode: int, split: str = "pretrain") -> tuple[np.ndarray, np.ndarray]:
    """((T, 16) observation.state, (T,) gripper command: -1 open, +1 close) of a pretrain human episode."""
    path = W / "data/robocasa365" / human_dir(task, split) / f"data/chunk-000/episode_{episode:06d}.parquet"
    frame = pd.read_parquet(path, columns=["observation.state", "action"])
    return np.stack(frame["observation.state"].values), np.stack(frame["action"].values)[:, 11]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="plans_v2")
    parser.add_argument("--split", default="pretrain")
    parser.add_argument("--sources", nargs="*", default=list(SOURCES))
    parser.add_argument("--tasks", nargs="*", default=None, help="only these tasks (default: all in the sources)")
    args = parser.parse_args()
    out = W / "runs/rc365_plan" / args.out
    counts: dict[str, dict] = {}
    seen: set[tuple[str, int]] = set()
    for source in args.sources:
        for path in sorted((W / source / "episodes").glob(f"{args.split}_*.json")):
            result = json.loads(path.read_text())
            if args.tasks and result["task"] not in args.tasks:
                continue
            if (result["task"], result["episode"]) in seen:  # AFFO-15 and the pick-task run overlap on a few episodes
                continue
            seen.add((result["task"], result["episode"]))
            row = counts.setdefault(
                result["task"], {"records": 0, "labelled": 0, "plan_steps": 0, "steps": 0, "kinds": {}})
            row["records"] += 1
            state, gripper = read_episode(result["task"], result["episode"], args.split)
            found = event_from_result(result, state)
            if found is None:
                continue
            event, step = found
            plans = episode_plans(event, step, state[:, 7:10])
            target = out / result["task"] / f"episode_{result['episode']:06d}.npz"
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target, plans=plans, rel=state[:, 7:10], gripper=gripper, event_step=step,
                                kind=event.kind, contact=event.contact,
                                approach=event.approach, closing=event.closing, motion=event.motion, turn=event.turn)
            row["labelled"] += 1
            row["plan_steps"] += step + 1
            row["steps"] += len(state)
            row["kinds"][event.kind] = row["kinds"].get(event.kind, 0) + 1
            for name in ("approach", "motion", "turn"):
                row[f"{name}_set"] = row.get(f"{name}_set", 0) + int(np.linalg.norm(getattr(event, name)) > 0)
    (out / "summary.json").write_text(json.dumps(counts, indent=2))
    for task, row in counts.items():
        print(task, row)


if __name__ == "__main__":
    main()
