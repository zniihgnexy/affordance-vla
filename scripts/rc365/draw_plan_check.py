"""Look at route D: frames of pretrain demonstrations with the plan drawn on (AFFO-20; CPU).

One row per (task, episode); columns are steps before the event (and the event). `--shift` draws a moved plan
(a seeded random shift of the contact, like a counterfactual sample) instead of the demonstrated one.

  /data/xinyizheng/envs/starvla/bin/python scripts/rc365/draw_plan_check.py --out runs/rc365_plan/draw_check.png
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import av
import numpy as np
from PIL import Image

from affordance_vla.plan.rc365_plan import plan_vector
from affordance_vla.sim.rc365_plan_draw import draw_plan, load_cameras
from affordance_vla.training.rc365_plan_data import load_episode_plan
from affordance_vla.training.rc365_plan_samples import shifted_contact

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
CAMERA = "robot0_agentview_left"
HUMAN = "v1.0/pretrain/atomic/{task}/20250819/lerobot"


def read_frames(task: str, episode: int, steps: list[int]) -> list[Image.Image]:
    path = W / "data/robocasa365" / HUMAN.format(task=task) / "videos/chunk-000" / f"observation.images.{CAMERA}"
    wanted, frames = set(steps), {}
    with av.open(str(path / f"episode_{episode:06d}.mp4")) as container:
        for index, frame in enumerate(container.decode(video=0)):
            if index in wanted:
                frames[index] = frame.to_image()
    return [frames[s] for s in steps]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    tasks = ["OpenDrawer", "CoffeeSetupMug", "TurnOffStove", "TurnOnSinkFaucet"]
    parser.add_argument("--tasks", nargs="+", default=tasks)
    parser.add_argument("--episode", type=int, default=3)
    parser.add_argument("--before", type=int, nargs="+", default=[60, 30, 10, 0])
    parser.add_argument("--shift", action="store_true")
    parser.add_argument("--out", default="runs/rc365_plan/draw_check.png")
    args = parser.parse_args()
    camera = load_cameras()[CAMERA]
    rows = []
    for task in args.tasks:
        episode = load_episode_plan(W / "runs/rc365_plan/plans_v1", task, args.episode)
        steps = [max(episode.event_step - b, 0) for b in args.before]
        floor = episode.rel[:, 2].min() - 0.02
        moved = shifted_contact(np.random.default_rng(args.episode), episode.event.contact, floor)
        images = []
        for step, frame in zip(steps, read_frames(task, args.episode, steps)):
            plan = plan_vector(episode.event.moved(moved) if args.shift else episode.event, episode.rel[step])
            images.append(np.asarray(draw_plan(frame, plan, episode.rel[step], camera)))
        rows.append(np.concatenate(images, axis=1))
    out = W / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, axis=0)).save(out)
    print(out)


if __name__ == "__main__":
    main()
