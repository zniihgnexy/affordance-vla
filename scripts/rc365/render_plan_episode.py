"""Render recorded plan-following episodes to video, with the plan's contact marked (AFFO-20; CPU, software rendering).

Reads the folders `record_states` wrote (`model.xml.gz`, `ep_meta.json`, `states.npz`, `episode.json`), sets the
simulator to each recorded state, renders the left agent-view camera and draws the contact of the plan the policy was given at that
moment (red disc; the plan of the latest policy query). Several folders are put side by side, one caption each: the same
seed given the true and the moved plan.

  source envs/server/robocasa365_env.sh
  PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/render_plan_episode.py \\
      --states <eval run>/states/OpenDrawer_A_true_000 --states <eval run>/states/OpenDrawer_A_moved_000 \\
      --label "true plan" --label "moved plan" --out video.mp4
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
from pathlib import Path

import numpy as np

from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.rc365_project import camera_from, caption, draw_point

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
CAMERA, SIZE, EVERY = "robot0_agentview_left", 256, 2
RED = (230, 30, 30)


def load_episode(folder: Path) -> tuple[dict, dict]:
    """(the episode as `robocasa365.reset_to_episode` wants it, the episode.json of the recording)."""
    states = np.load(folder / "states.npz")["states"]
    with gzip.open(folder / "model.xml.gz", "rt") as handle:
        model = handle.read()
    meta = json.loads((folder / "ep_meta.json").read_text())
    return {"states": states, "model": model, "ep_meta": meta}, json.loads((folder / "episode.json").read_text())


def frames_of(env, folder: Path, steps: int | None) -> list[np.ndarray]:
    episode, info = load_episode(folder)
    rc.reset_to_episode(env, episode)
    queries = info["plan_queries"]
    out = []
    for step in range(0, len(episode["states"]) if steps is None else min(steps, len(episode["states"])), EVERY):
        rc.set_state(env, episode["states"][step])
        latest = [q for q in queries if q["step"] <= step]
        image = rc.render_view(env, CAMERA, SIZE)["rgb"].copy()
        if latest and any(latest[-1]["plan"][18:21]):  # a plan was given (the kind part is not all zero)
            draw_point(image, camera_from(env, CAMERA, SIZE), np.asarray(latest[-1]["contact_world"]), RED)
        out.append(image)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--states", type=Path, action="append", required=True)
    parser.add_argument("--label", action="append", default=[])
    parser.add_argument("--steps", type=int, help="render only the first N environment steps")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import imageio.v2 as imageio

    task = args.states[0].name.rsplit("_", 3)[0]  # <Task>_<condition>_<given>_<index>
    env = rc.make_env(rc.dataset_dir(W / "data/robocasa365", task, "pretrain"))
    columns = [frames_of(env, folder, args.steps) for folder in args.states]
    labels = [args.label[k] if k < len(args.label) else folder.name for k, folder in enumerate(args.states)]
    video = [np.concatenate([caption(c[i], label) for c, label in zip(columns, labels)], axis=1)
             for i in range(min(len(c) for c in columns))]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(args.out, video, fps=20 // EVERY, codec="libx264", quality=6)
    print(args.out, len(video), "frames")


if __name__ == "__main__":
    main()
