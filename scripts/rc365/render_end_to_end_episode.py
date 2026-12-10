"""Watch one end-to-end closed-loop episode: the learned map's contact and the true contact side by side (AFFO-60,
S3-2).

Reads the folder `record_states` wrote for an episode of the predicted-plan run (the first 3 episodes of every task:
`<run>/states/<Task>_A_true_<index>`), sets the simulator to each recorded state and renders the left agent-view camera
twice: left, the contact the policy was given (the map's, red disc); right, the true contact (the oracle's, green disc).
Needs the robocasa365 environment; CPU, software rendering.

  source envs/server/robocasa365_env.sh
  PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/render_end_to_end_episode.py \
      --states \
          $W/runs/affordance_module/s3_2_end_to_end_v1/closed_loop/s3_2_F_4000_pred_plan/states/OpenDrawer_A_true_000 \
      --out $W/runs/affordance_module/s3_2_end_to_end_v1/OpenDrawer_000.mp4
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
from render_plan_episode import CAMERA, EVERY, SIZE, load_episode

from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.rc365_project import camera_from, caption, draw_point

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
RED, GREEN = (230, 30, 30), (30, 200, 60)


def frames_of(env, folder: Path, steps: int | None) -> list[np.ndarray]:
    episode, info = load_episode(folder)
    rc.reset_to_episode(env, episode)
    queries = info["plan_queries"]
    out = []
    for step in range(0, len(episode["states"]) if steps is None else min(steps, len(episode["states"])), EVERY):
        rc.set_state(env, episode["states"][step])
        latest = [q for q in queries if q["step"] <= step]
        base = rc.render_view(env, CAMERA, SIZE)["rgb"]
        left, right = base.copy(), base.copy()
        camera = camera_from(env, CAMERA, SIZE)
        if latest:
            if latest[-1]["contact_world"] is not None and any(latest[-1]["plan"][18:21]):
                draw_point(left, camera, np.asarray(latest[-1]["contact_world"]), RED)
            draw_point(right, camera, np.asarray(latest[-1]["contact_true_world"]), GREEN)
        out.append(
            np.concatenate(
                [
                    caption(left, "learned map's contact (given to the policy)"),
                    caption(right, "true contact (the oracle's)"),
                ],
                axis=1,
            )
        )
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--states", type=Path, required=True)
    parser.add_argument("--steps", type=int, help="render only the first N environment steps")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import imageio.v2 as imageio

    task = args.states.name.rsplit("_", 3)[0]
    env = rc.make_env(rc.dataset_dir(W / "data/robocasa365", task, "pretrain"))
    video = frames_of(env, args.states, args.steps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(args.out, video, fps=20 // EVERY, codec="libx264", quality=6)
    print(args.out, len(video), "frames")


if __name__ == "__main__":
    main()
