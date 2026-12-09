"""Replay one demonstration of RoboCasa365 and draw its interaction sphere on the rendered frames (AFFO-32).

The sphere is computed live from the simulator (the same code as scripts/data/rc365_interaction_extract.py), at the
five moments t0-20, -10, 0, +10, +20 of the event (a figure, `--mode stills`) or at every step of that window (a video,
`--mode video`). Drawn: the surface points inside the sphere (green: the target, light blue: everything else, only where
the camera sees them), the interaction surface (magenta), the finger-target contacts (red) and the sphere's outline.
The picture is cropped around the gripper. Software rendering, CPU only.

  source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
  "$RC365_PYTHON" scripts/data/rc365_interaction_overlay.py --task OpenDrawer --split pretrain --episode 0 \\
      [--mode video] [--radius 0.10] [--out DIR]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import cv2
import numpy as np

from affordance_vla.plan import rc365_events as ev
from affordance_vla.plan import rc365_interaction as ia
from affordance_vla.plan import rc365_interaction_io as io
from affordance_vla.sim import rc365_project as proj
from affordance_vla.sim import rc365_sphere as sph
from affordance_vla.sim import robocasa365 as rc

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"
GREEN, BLUE, MAGENTA, RED, WHITE = (40, 170, 60), (235, 190, 110), (200, 40, 170), (40, 40, 220), (255, 255, 255)
RENDER, CROP = 768, 300  # rendered size and the crop around the gripper, pixels


def find_event(work: Path, task: str, split: str, episode: int, index: int, extract: str) -> dict:
    results = [r for r in ev.load_results(work / extract) if (r["task"], r["split"]) == (task, split)]
    chosen = [e for e in io.select_events([r for r in results if r["episode"] == episode]) if e]
    if index >= len(chosen):
        raise SystemExit(f"{task} {split} episode {episode} has {len(chosen)} events, not {index + 1}")
    return chosen[index]


def draw_circle(image, cam, origin, rot, radius, plane: int, colour) -> None:
    """A great circle of the sphere in the gripper-frame plane perpendicular to axis `plane`."""
    angle = np.linspace(0, 2 * np.pi, 64)
    local = np.zeros((64, 3))
    a, b = [i for i in range(3) if i != plane]
    local[:, a], local[:, b] = radius * np.cos(angle), radius * np.sin(angle)
    uv, depth = proj.project(cam, origin + local @ rot.T)
    if np.isfinite(uv).all() and (depth > 0).all():
        cv2.polylines(image, [uv.astype(np.int32)], True, colour, 1, cv2.LINE_AA)


def frame_image(env, cam_name: str, m: dict, radius: float, label: str) -> np.ndarray:
    view = rc.render_view(env, cam_name, RENDER, depth=True)
    image = np.ascontiguousarray(view["rgb"][:, :, ::-1])
    cam = proj.camera_from(env, cam_name, RENDER)
    origin, rot = m["origin_world"], m["rot_world"]
    m = ia.crop(m, radius)
    world = origin + m["points"].astype(float) @ rot.T
    uv, depth = proj.project(cam, world)
    seen = proj.visible(uv, depth, view["depth"])
    for target, colour in ((False, BLUE), (True, GREEN)):
        for x, y in uv[seen & (m["is_target"] == target)]:
            cv2.circle(image, (int(x), int(y)), 2, colour, -1, cv2.LINE_AA)
    for local, colour, size in ((m["iface_points"], MAGENTA, 2), (m["contact_pos"], RED, 4)):
        if len(local):
            for x, y in proj.project(cam, origin + local.astype(float) @ rot.T)[0]:
                if np.isfinite(x) and np.isfinite(y):
                    cv2.circle(image, (int(x), int(y)), size, colour, -1, cv2.LINE_AA)
    for plane in range(3):
        draw_circle(image, cam, origin, rot, radius, plane, WHITE)
    centre = proj.project(cam, origin)[0][0]
    x0 = int(np.clip(centre[0] - CROP / 2, 0, RENDER - CROP))
    y0 = int(np.clip(centre[1] - CROP / 2, 0, RENDER - CROP))
    return proj.caption(np.ascontiguousarray(image[y0 : y0 + CROP, x0 : x0 + CROP]), label)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", required=True)
    ap.add_argument("--split", default="pretrain")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--event", type=int, default=0, help="which event of the episode (0 for the part tasks)")
    ap.add_argument("--mode", choices=("stills", "video"), default="stills")
    ap.add_argument("--radius", type=float, default=0.10)
    ap.add_argument("--extract", default="runs/rc365_labels/extract_v1", help="the extraction the event comes from")
    ap.add_argument("--camera", default="robot0_agentview_left")
    ap.add_argument("--out", default=str(REPO / "report/media/weekly_2026_11_30/interaction_sphere/demo"))
    args = ap.parse_args()
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    event = find_event(work, args.task, args.split, args.episode, args.event, args.extract)
    ds = rc.dataset_dir(work / "data/robocasa365", args.task, args.split)
    env, episode = rc.make_env(ds), rc.load_episode(ds, args.episode, actions=False)  # states only: no lerobot
    rc.reset_to_episode(env, episode)
    root = env.objects[event["object"]].root_body if event["kind"] == "object" else event["part"]
    body = env.sim.model.body_name2id(root)
    rig = sph.SphereRig(env, body)
    t0 = event["step"]
    steps = [t0 + o for o in io.OFFSETS] if args.mode == "stills" else range(t0 - 20, t0 + 21)
    frames = []
    for t in (t for t in steps if 0 <= t < len(episode["states"])):
        rc.set_state(env, episode["states"][t])
        m = sph.moment(rig, 0)
        frames.append(frame_image(env, args.camera, m, args.radius, f"{args.task} ep{args.episode}  t0{t - t0:+d}"))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{args.split}_{args.task}_{args.episode:04d}_{args.event}_r{int(round(args.radius * 100)):02d}"
    if args.mode == "stills":
        path = out / f"{stem}_stills.png"
        cv2.imwrite(str(path), np.concatenate(frames, axis=1))
    else:
        path = out / f"{stem}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, frames[0].shape[1::-1])
        for f in frames:
            writer.write(f)
        writer.release()
    (out / f"{stem}.json").write_text(json.dumps({"event": event["task"], "step": t0, "radius": args.radius}))
    print(path)


if __name__ == "__main__":
    main()
