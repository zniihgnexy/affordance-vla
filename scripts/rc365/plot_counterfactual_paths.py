"""Figure: the demonstrated path and the rewritten path of counterfactual samples (AFFO-20; CPU).

Three real examples (a drawer, a mug, a faucet): the gripper path of a pretrain demonstration from a step to its event
(grey), the path the rewritten action chunk asks for when the contact is moved (colour), the old and the new contact.
Left: top view (base-frame x, y); right: side view (x, z).

  /data/xinyizheng/envs/starvla/bin/python scripts/rc365/plot_counterfactual_paths.py \
      --out report/media/weekly_2026_11_30/plan_obedience
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from affordance_vla.training.rc365_plan_data import load_episode_plan  # noqa: E402
from affordance_vla.training.rc365_plan_samples import chunk_path, moved_chunk, shifted_contact  # noqa: E402

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
HUMAN = "v1.0/pretrain/atomic/{task}/20250819/lerobot"
HORIZON = 16
# (task, first episode to try, steps before the event)
EXAMPLES = (("OpenDrawer", 3, 28), ("CoffeeSetupMug", 3, 30), ("TurnOnSinkFaucet", 3, 30))


def demo_chunk(task: str, episode: int, step: int) -> np.ndarray:
    """The loader's chunk of a human demonstration: [pos, rot, gripper, base motion, mode] of 16 steps."""
    path = W / "data/robocasa365" / HUMAN.format(task=task) / f"data/chunk-000/episode_{episode:06d}.parquet"
    action = np.stack(pd.read_parquet(path, columns=["action"])["action"].values)[step:step + HORIZON]
    return np.concatenate([action[:, 5:8], action[:, 8:11], action[:, 11:12], action[:, 0:4], action[:, 4:5]], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="report/media/weekly_2026_11_30/plan_obedience")
    parser.add_argument("--table", default="runs/rc365_plan/plans_v1")
    args = parser.parse_args()
    fig, axes = plt.subplots(len(EXAMPLES), 2, figsize=(8, 3.2 * len(EXAMPLES)))
    for row, (task, ep, before) in enumerate(EXAMPLES):
        moved = None
        while moved is None:  # the first episode from `ep` whose sample can be moved (it is far enough from the event)
            episode = load_episode_plan(W / args.table, task, ep)
            step = episode.event_step - before
            chunk = demo_chunk(task, ep, step)
            contact = shifted_contact(np.random.default_rng(row), episode.event.contact, episode.rel[:, 2].min() - 0.02)
            moved = moved_chunk(episode, step, chunk, contact)
            ep += 1
        demo = episode.rel[step:episode.event_step + 1]
        asked = chunk_path(episode.rel[step], moved[0])
        for ax, (a, b), name in zip(axes[row], ((0, 1), (0, 2)), ("top (x, y)", "side (x, z)")):
            ax.plot(demo[:, a], demo[:, b], "-", color="0.55", label="demonstrated path")
            ax.plot(asked[:, a], asked[:, b], "-o", color="tab:red", ms=3, label="path asked by the rewritten chunk")
            ax.plot(*episode.event.contact[[a, b]], "s", color="0.2", label="demonstrated contact")
            ax.plot(*contact[[a, b]], "*", color="tab:red", ms=12, label="moved contact")
            ax.set_title(f"{task}: {name}", fontsize=9)
            ax.set_aspect("equal")
    axes[0][0].legend(fontsize=6)
    fig.tight_layout()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "counterfactual_paths.png", dpi=130)
    print(out / "counterfactual_paths.png")


if __name__ == "__main__":
    main()
