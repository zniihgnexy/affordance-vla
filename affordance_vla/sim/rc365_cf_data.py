"""Replay, render and store counterfactual episodes in the format of the RoboCasa365 LeRobot bundles (AFFO-63,
S4-1; CPU).

`replay_render(env, episode)`: replay the recorded actions from the first state (the same path as a verification),
render the three cameras of the bundle, build the 16-d `observation.state` (base position 3, base quaternion 4, eef
position in the base frame 3, eef quaternion in the base frame 4, gripper qpos 2; checked against the bundles) and
check the end state.

`write_bundle(root, task, samples, base_ds)`: a LeRobot v2.1 folder (`data/*.parquet`, `videos/*/*.mp4`, `meta/`,
`extras/`) with the same columns, features and `extras` as the bundles of `scripts/data/fetch_robocasa365.sh`, so
that it
loads through the loaders and registry of the AFFO-16 runs. `stats_gr00t.json` is not written: the GR00T loader of
starVLA builds it on first use (as for any bundle without one).
"""

from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path

import numpy as np

from affordance_vla.sim import robocasa365 as rc

CAMERAS = ("robot0_eye_in_hand", "robot0_agentview_left", "robot0_agentview_right")
SIZE = 256
FPS = 20
STATE_KEYS = (
    "robot0_base_pos",
    "robot0_base_quat",
    "robot0_base_to_eef_pos",
    "robot0_base_to_eef_quat",
    "robot0_gripper_qpos",
)


def state16(env) -> np.ndarray:
    obs = env._get_observations(force_update=True)
    return np.concatenate([np.asarray(obs[k], float).ravel() for k in STATE_KEYS])


def render_cameras(env) -> list[np.ndarray]:
    return [rc.render_view(env, cam, SIZE)["rgb"] for cam in CAMERAS]


def replay_render(env, episode: dict, render: bool = True, only: set[int] | None = None) -> dict:
    """Replay `episode["actions"]` from its first state. Returns the frames per camera (T, H, W, 3), `state` (T, 16),
    `success` (the environment's check at the end), `success_step`, and `state_dev`, the largest difference between
    the replayed flat state and `episode["states"]` over all steps (0 for an exact replay). `only`: render just these
    steps (the review draws four keyframes of a failed attempt)."""
    rc.reset_to_episode(env, episode)
    frames = {cam: [] for cam in CAMERAS}
    states, dev, success_step = [], 0.0, None
    for t, action in enumerate(episode["actions"]):
        dev = max(dev, float(np.abs(env.sim.get_state().flatten() - episode["states"][t]).max()))
        states.append(state16(env))
        if render and (only is None or t in only):
            for cam, img in zip(CAMERAS, render_cameras(env)):
                frames[cam].append(img)
        env.step(action)
        if success_step is None and env._check_success():
            success_step = t + 1
    return {
        "frames": {cam: np.asarray(v, np.uint8) for cam, v in frames.items()} if render else {},
        "state": np.asarray(states),
        "success": bool(env._check_success()),
        "success_step": success_step,
        "state_dev": dev,
    }


def write_video(path: Path, frames: np.ndarray) -> None:
    """h264 / yuv420p mp4 at 20 fps, like the bundles' videos."""
    import av

    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=FPS)
        stream.width, stream.height, stream.pix_fmt = frames.shape[2], frames.shape[1], "yuv420p"
        stream.options = {"crf": "18"}
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def _tasks(base: Path, instructions: list[str], task: str) -> tuple[list[dict], dict[str, int]]:
    rows = [{"task_index": i, "task": text} for i, text in enumerate(instructions)]
    rows.append({"task_index": len(rows), "task": task})
    return rows, {r["task"]: r["task_index"] for r in rows}


def to_dataset_layout(actions: np.ndarray, ds: Path) -> np.ndarray:
    """Environment-native actions (eef pos 0:3, rot 3:6, gripper 6, base+torso 7:11, mode 11) in the column order of
    the LeRobot parquet of `ds` (its `modality.json`): the inverse of
    `robocasa.utils.lerobot_utils.reorder_lerobot_action`, which is what `rc.load_episode(...)["actions"]` applies."""
    import robocasa.utils.lerobot_utils as lu

    out = np.zeros_like(np.asarray(actions))
    for key, info in lu.get_modality_dict(ds)["action"].items():
        h0, h1 = lu.ACTION_KEY_ORDERING_HDF5[key]
        out[:, info["start"] : info["end"]] = np.asarray(actions)[:, h0:h1]
    return out


def write_bundle(root: Path, task: str, samples: list[dict], base_ds: Path) -> dict:
    """Write the kept samples of `task` as one LeRobot v2.1 folder at `root`. Each sample: `actions` (T, 12;
    environment-native, written in the parquet layout of `base_ds`), `state` (T, 16), `states` (T, n) flat
    simulator states, `instruction`, `videos` {camera: path}, `ep_meta`, `model` (xml text), optional `labels` (the
    sample's category_event.npz, copied to category_labels/). Existing files are never overwritten (a new `root`
    is required)."""
    import pandas as pd

    if root.exists():
        raise FileExistsError(f"{root} exists")
    info = json.loads((base_ds / "meta/info.json").read_text())
    instructions = sorted({s["instruction"] for s in samples})
    tasks, index = _tasks(base_ds, instructions, task)
    (root / "meta").mkdir(parents=True)
    for name in ("modality.json", "embodiment.json"):
        shutil.copy(base_ds / "meta" / name, root / "meta" / name)
    (root / "extras").mkdir(parents=True)
    shutil.copy(base_ds / "extras/dataset_meta.json", root / "extras/dataset_meta.json")
    (root / "meta/tasks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in tasks))
    episodes, total = [], 0
    for k, s in enumerate(samples):
        n = len(s["actions"])
        frame = pd.DataFrame(
            {
                "annotation.human.task_description": np.full(n, index[s["instruction"]], np.int64),
                "annotation.human.task_name": np.full(n, index[task], np.int64),
                "observation.state": list(s["state"]),
                "action": list(to_dataset_layout(s["actions"], base_ds)),
                "next.reward": np.zeros(n, np.float32),
                "next.done": np.arange(n) == n - 1,
                "timestamp": (np.arange(n) / FPS).astype(np.float32),
                "frame_index": np.arange(n, dtype=np.int64),
                "episode_index": np.full(n, k, np.int64),
                "index": np.arange(total, total + n, dtype=np.int64),
                "task_index": np.full(n, index[s["instruction"]], np.int64),
            }
        )
        out = root / f"data/chunk-000/episode_{k:06d}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(out)
        for cam, path in s["videos"].items():
            dst = root / f"videos/chunk-000/observation.images.{cam}/episode_{k:06d}.mp4"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(path, dst)
        extras = root / f"extras/episode_{k:06d}"
        extras.mkdir(parents=True)
        (extras / "ep_meta.json").write_text(json.dumps(s["ep_meta"]))
        with gzip.open(extras / "model.xml.gz", "wb") as fh:
            fh.write(s["model"].encode("utf-8"))
        np.savez_compressed(extras / "states.npz", states=s["states"])
        if s.get("labels"):  # the per-demonstration category label (plan-table fields of AFFO-20), same episode index
            dst = root / f"category_labels/episode_{k:06d}.npz"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(s["labels"], dst)
        episodes.append({"episode_index": k, "tasks": [s["instruction"]], "length": n})
        total += n
    (root / "meta/episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in episodes))
    info.update(total_episodes=len(samples), total_frames=total, total_tasks=len(tasks), total_videos=3 * len(samples))
    info["total_chunks"], info["splits"] = 1, {"train": f"0:{len(samples)}"}
    (root / "meta/info.json").write_text(json.dumps(info, indent=2))
    return {"episodes": len(samples), "frames": total, "instructions": instructions}
