"""R0 review, step 2 (CPU, software rendering): replay the recorded episodes of S3-2 and draw what the review shows.

For every task and for the episodes with simulator states (index 0-2) of both runs, the map plan
(`s3_2_F_4000_pred_plan`) and the true plan (`s2_2_F_4000_plan_A`, same seeds), the states are set one by one and
(1) the gripper's world position, the base pose and the left camera's pose at every step go to `traj_<plan>.npz`;
(2) the four key frames (approach, contact, 1 s after contact, end; rule in `r0_replay.key_steps`) are rendered with the
overlay; (3) a side-by-side video (map plan | true plan) of at most 20 s is written. Overlays: the map's cells as
points (map plan only), the contact the policy was given (blue), the true contact (green), the gripper's path so far
(orange). Needs the project env with the simulator (`source envs/server/project_env.sh rc365`).

  source envs/server/project_env.sh rc365
  PYTHONPATH=$W/repos/starVLA_rc365:$PWD python scripts/rc365/r0_replay_states.py --task OpenDrawer
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from render_plan_episode import load_episode  # the recording reader of AFFO-20

from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.rc365_afford_labels import base_pose
from affordance_vla.sim.rc365_project import camera_from
from affordance_vla.viz.r0_maps import heat_points_world, view_maps
from affordance_vla.viz.r0_numbers import map_check
from affordance_vla.viz.r0_overlay import add_note, overlay_frame
from affordance_vla.viz.r0_replay import KEY_EXT, KEY_NAMES, key_notes, key_steps, query_before, video_stride

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
AM = W / "runs/affordance_module"
PRED = AM / "s3_2_end_to_end_v1/closed_loop/s3_2_F_4000_pred_plan/states"
TRUE = AM / "s2_2_injection_v1/closed_loop/s2_2_F_4000_plan_A/states"
CAMERA, SIZE, FPS = "robot0_agentview_left", 256, 10
VIDEO_PARAMS = [
    "-crf",
    "30",
    "-preset",
    "slow",
    "-pix_fmt",
    "yuv420p",
]  # about 0.18 MB per 15 s video (media budget 40 MB)
KEY_QUALITY = 82


def eef_world(env) -> np.ndarray:
    robot = env.robots[0]
    site = robot.eef_site_id
    site = site["right"] if isinstance(site, dict) else site
    return env.sim.data.site_xpos[site].copy()


def replay(env, folder: Path) -> dict:
    """Walk through the states of `folder`: the gripper's world position and the base pose at every step."""
    episode, info = load_episode(folder)
    rc.reset_to_episode(env, episode)
    queries = info["plan_queries"]
    n = len(episode["states"])
    eef, base_r, base_t = np.zeros((n, 3)), np.zeros((n, 3, 3)), np.zeros((n, 3))
    for step in range(n):
        rc.set_state(env, episode["states"][step])
        eef[step] = eef_world(env)
        base_r[step], base_t[step] = base_pose(env)
    return {
        "eef": eef,
        "base_r": base_r,
        "base_t": base_t,
        "queries": queries,
        "episode": episode,
        "info": info,
        "n": n,
    }


def render_steps(env, rec: dict, steps: list[int], heat, label: str) -> dict[int, np.ndarray]:
    out = {}
    for step in steps:
        rc.set_state(env, rec["episode"]["states"][step])
        q = query_before(rec["queries"], step)
        base = rc.render_view(env, CAMERA, SIZE)["rgb"]
        q = q or rec["queries"][0]
        given = None if not any(q["plan"][18:21]) else np.asarray(q["contact_world"])
        true = np.asarray(
            q.get("contact_true_world", q["contact_world"])
        )  # the true-plan run's given contact IS the true one
        out[step] = overlay_frame(
            base,
            camera_from(env, CAMERA, SIZE),
            given if "contact_true_world" in q else None,
            true,
            rec["eef"][: step + 1 : 2],
            heat,
            label,
        )
    return out


def main() -> None:
    import imageio.v2 as imageio

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", required=True)
    ap.add_argument(
        "--maps",
        default="runs/affordance_module/s3_v_review_v1/maps_gpu/cuda_bf16_text_model",
        help="recomputed maps with their compare.json: the overlay uses the episodes that match their saved plan within 1 mm",
    )
    ap.add_argument("--out", default="runs/affordance_module/s3_v_review_v1/replay")
    ap.add_argument("--indices", type=int, nargs="*", default=[0, 1, 2])
    args = ap.parse_args()
    out = W / args.out / args.task
    out.mkdir(parents=True, exist_ok=True)
    compare = W / args.maps / "compare.json"
    ok = {r["id"] for r in json.loads(compare.read_text()) if map_check(r)["ok"]} if compare.exists() else set()
    env = rc.make_env(rc.dataset_dir(W / "data/robocasa365", args.task, "pretrain"))
    for index in args.indices:
        name = f"{args.task}_A_true_{index:03d}"
        recs = {"map": replay(env, PRED / name), "true": replay(env, TRUE / name)}
        seed = recs["map"]["info"]["seed"]
        frames_npz = np.load(W / "runs/affordance_module/s3_2_end_to_end_v1/frames" / f"{args.task}_{seed}.npz")
        maps_file = W / args.maps / f"{args.task}_{seed}.npz"
        use = f"{args.task}_{seed}" in ok and maps_file.exists()
        heat = heat_points_world(frames_npz, view_maps(frames_npz, np.load(maps_file))) if use else None
        video, ids = {}, f"{args.task}_{seed}"
        for plan, rec in recs.items():
            np.savez_compressed(
                out / f"{ids}_{plan}_traj.npz", eef=rec["eef"], base_r=rec["base_r"], base_t=rec["base_t"]
            )
            keys = key_steps(rec["eef"], rec["queries"], rec["info"]["plan"].get("first_event_step"), rec["n"])
            label = f"{'learned-map plan' if plan == 'map' else 'true plan'}  {'SUCCESS' if rec['info']['success'] else 'FAIL'}"
            shots = render_steps(env, rec, sorted(set(keys.values())), heat if plan == "map" else None, label)
            first = rec["info"]["plan"].get("first_event_step")
            notes = key_notes(rec["eef"], rec["queries"], first, rec["n"])
            for k in KEY_NAMES:
                shot = add_note(shots[keys[k]], notes[k]) if k in notes else shots[keys[k]]
                imageio.imwrite(out / f"{ids}_{plan}_key_{k}.{KEY_EXT}", shot, quality=KEY_QUALITY)
            json.dump({"steps": keys, "notes": notes, "n_states": rec["n"]}, open(out / f"{ids}_{plan}_keys.json", "w"))
            stride = video_stride(rec["n"], FPS)
            video[plan] = (list(range(0, rec["n"], stride)), rec)
        length = max(len(video["map"][0]), len(video["true"][0]))
        cols = {}
        for plan, (steps, rec) in video.items():
            label = f"{'learned-map plan' if plan == 'map' else 'true plan'}  {'SUCCESS' if rec['info']['success'] else 'FAIL'}"
            cols[plan] = render_steps(env, rec, steps, heat if plan == "map" else None, label)
        frames = []
        for i in range(length):
            pair = [cols[p][video[p][0][min(i, len(video[p][0]) - 1)]] for p in ("map", "true")]
            frames.append(np.concatenate(pair, axis=1))
        imageio.mimwrite(out / f"{ids}.mp4", frames, fps=FPS, codec="libx264", output_params=VIDEO_PARAMS)
        print(ids, len(frames), "frames", flush=True)
    env.close()


if __name__ == "__main__":
    main()
