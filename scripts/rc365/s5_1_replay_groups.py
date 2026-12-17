"""Watch one S5-1 episode, the four groups side by side (AFFO-66; CPU, offscreen, software rendering).

Same seed, same kitchen: for the cell and index it reads the simulator states each group recorded
(`<eval>/<group>/replay/<cell>/<task>_<index>/`, written by the evaluation client), sets the simulator to every state and renders the
left agent-view camera once per group, one column per group: green disc = the true contact point on the handle, blue disc = the
contact in the plan the policy was given (while the plan lasts; C0 has none, its column says so), red disc = (K-Pred) the map's
contact. The caption of every column says the group and whether the episode succeeded. A group that has no recording of the episode
is left out.

  source envs/server/robocasa365_env.sh
  PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/s5_1_replay_groups.py --cell M_tall_thin --index 0 \
      --out $W/runs/rc365_category/s5_1_v1/eval/M_tall_thin_000.mp4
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
TASK = {"M": "CoffeeSetupMug", "D": "OpenDrawer"}
GROUPS = ("C0", "I-GT", "K-GT", "K-Pred")
GREEN, BLUE, RED = (30, 200, 60), (40, 90, 230), (230, 30, 30)


def group_frames(env, folder: Path, group: str) -> tuple[list[np.ndarray], str]:
    episode, info = load_episode(folder)
    rc.reset_to_episode(env, episode)
    true = (info.get("plan") or {}).get("start", {}).get("point_world")
    queries = info["plan_queries"]
    frames = []
    for step in range(0, len(episode["states"]), EVERY):
        rc.set_state(env, episode["states"][step])
        image = rc.render_view(env, CAMERA, SIZE)["rgb"].copy()
        camera = camera_from(env, CAMERA, SIZE)
        if true is not None:
            draw_point(image, camera, np.asarray(true), GREEN)
        latest = [q for q in queries if q["step"] <= step]
        if group != "C0" and latest and any(latest[-1]["plan"][18:21]):  # a plan was given
            draw_point(image, camera, np.asarray(latest[-1]["contact_world"]), RED if group in ("K-Pred", "K-Pred-Reg") else BLUE)
        frames.append(image)
    verdict = "success" if info.get("success") else "failed"
    return frames, f"{group}{' (no plan)' if group == 'C0' else ''}: {verdict}, {info.get('steps')} steps"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", type=Path, default=W / "runs/rc365_category/s5_1_v1/eval")
    ap.add_argument("--cell", required=True, help="e.g. M_tall_thin")
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--groups", nargs="+", default=list(GROUPS))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    import imageio.v2 as imageio

    task = TASK[args.cell[0]]
    env = rc.make_env(rc.dataset_dir(W / "data/robocasa365", task, "pretrain"))
    columns = []
    for group in args.groups:
        folder = args.eval / group / "replay" / args.cell / f"{task}_{args.index:03d}"
        if folder.exists():
            frames, text = group_frames(env, folder, group)
            columns.append([caption(f, text) for f in frames])
    if not columns:
        raise SystemExit(f"no recording of {args.cell} {args.index} under {args.eval}")
    length = max(len(c) for c in columns)
    video = [np.concatenate([c[min(k, len(c) - 1)] for c in columns], axis=1) for k in range(length)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(args.out, video, fps=20 // EVERY, codec="libx264", quality=6)
    print(args.out, len(video), "frames,", len(columns), "groups")


if __name__ == "__main__":
    main()
