"""Closed-loop evaluation of a starVLA policy server in RoboCasa365 kitchens (CPU simulator, software rendering).

Three conditions separate "instances the policy has seen" from "instances it has not":
  A  pretrain kitchens, pretrain object instances (everything seen)
  B  pretrain kitchens, target object instances   (only the object instances are new)
  C  target kitchens,   target object instances   (the official evaluation setting)
The inputs follow training (affordance_vla.sim.rc365_policy_io); every episode has its own seed, so the
same (base seed, task, condition, index) always rebuilds the same kitchen and objects.
Success is RoboCasa's own: the task check holds at some step. An episode ends at the first success or at
the task horizon (the official loop runs successful episodes to the horizon too; the metric is the same).
Needs the robocasa365 environment (source envs/server/robocasa365_env.sh) and the starVLA snapshot on PYTHONPATH.
"""
from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from affordance_vla.sim.rc365_policy_io import (
    CAMERAS,
    LANGUAGE_KEY,
    action_steps,
    build_example,
    episode_seed,
)
from affordance_vla.sim.rc365_probe import make_probes

CONDITIONS: dict[str, dict[str, Any]] = {
    "A": {"split": "pretrain"},
    "B": {"split": None, "obj_instance_split": "target", "layout_ids": -2, "style_ids": -2},
    "C": {"split": "target"},
}
VIDEO_EVERY = 2  # one video frame per two environment steps (10 Hz, as the starVLA example)


def task_horizon(task: str) -> int:
    """RoboCasa v1.0.1's own episode length of an atomic task."""
    from robocasa.utils.dataset_registry import ATOMIC_TASK_DATASETS

    return int(ATOMIC_TASK_DATASETS[task]["horizon"])


def make_env(task: str, condition: str):
    """The gym environment of `task` under one condition; the scene is drawn at each `reset(seed=...)`."""
    import gymnasium as gym
    import robocasa.wrappers.gym_wrapper  # noqa: F401  (registers robocasa/<Task>)

    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {sorted(CONDITIONS)}, got {condition!r}")
    return gym.make(f"robocasa/{task}", enable_render=True, **CONDITIONS[condition])


class ServerPolicy:
    """A starVLA websocket policy server as a function from an example to an un-normalised action chunk."""

    def __init__(self, host: str, port: int) -> None:
        from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy

        self.client = WebsocketClientPolicy(host, port)
        self.metadata = self.client.get_server_metadata()

    def __call__(self, example: dict) -> np.ndarray:
        response = self.client.predict_action({"examples": [example], "do_sample": False, "unnorm_key": None})
        return np.asarray(response["data"]["actions"])[0]

    def close(self) -> None:
        self.client.close()


def _plain(value: Any) -> Any:
    """A numpy scalar as the Python number it holds (JSON cannot write numpy integers)."""
    return value.item() if isinstance(value, np.generic) else value


def record_line(record: dict[str, Any]) -> str:
    """An episode record as one JSON line (numpy scalars written as plain numbers)."""
    import json

    return json.dumps(record, default=_plain)


def _write_video(frames: list[np.ndarray], path: Path) -> None:
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(path, frames, fps=20 // VIDEO_EVERY, codec="libx264", quality=6)


def run_episode(
    env: Any,
    policy: Callable[[dict], np.ndarray],
    seed: int,
    horizon: int,
    n_act: int,
    video_path: Path | None = None,
    probes: Sequence[Any] = (),
    plan: Any = None,
    recorder: Any = None,
) -> dict[str, Any]:
    """One episode from the scene drawn by `seed`; returns its record (success, steps, a coarse trace).

    `probes` (affordance_vla.sim.rc365_probe) add their results to the record under their names; none by default.
    `plan` (affordance_vla.sim.rc365_plan_feed.PlanFeed) gives the policy a plan and adds `plan` to the record;
    `recorder` (StateRecorder) writes the episode's simulator states; both None by default (the record is then
    unchanged).
    """
    started = time.time()
    obs, _ = env.reset(seed=seed)
    for probe in probes:
        probe.reset()
    if plan is not None:
        plan.reset(env, seed, obs)
    if recorder is not None:
        recorder.start(env, seed)
    steps, first_success, queries, policy_seconds = 0, None, 0, 0.0
    trace: list[list[float]] = []
    quats: list[list[float]] = []  # AFFO-59, only with a plan feed that records the pose
    frames: list[np.ndarray] = []
    while steps < horizon and first_success is None:
        asked = time.perf_counter()
        example = build_example(obs) if plan is None else plan.example(obs, steps)
        chunk = action_steps(policy(example), n_act)
        policy_seconds += time.perf_counter() - asked
        queries += 1
        eef = np.round(obs["state.end_effector_position_relative"], 3)
        trace.append([steps, *eef, float(obs["state.gripper_qpos"][0])])
        if plan is not None and plan.record_pose:
            quats.append(np.round(obs["state.end_effector_rotation_relative"], 4).tolist())
        for action in chunk:
            if video_path is not None and steps % VIDEO_EVERY == 0:
                frames.append(obs[f"video.{CAMERAS[0]}"])
            obs, _, _, _, info = env.step(action)
            steps += 1
            for probe in probes:
                probe.step()
            if plan is not None:
                plan.after_step(obs, action)
            if recorder is not None:
                recorder.step(action)
            if info["success"]:
                first_success = steps
                break
            if steps >= horizon:
                break
    if video_path is not None:
        _write_video(frames, video_path)
    inner = getattr(env, "env", None)
    record = {
        "seed": seed,
        "success": first_success is not None,
        "first_success_step": first_success,
        "steps": steps,
        "horizon": horizon,
        "seconds": round(time.time() - started, 1),
        "queries": queries,
        "policy_seconds": round(policy_seconds, 1),
        "lang": str(obs.get(LANGUAGE_KEY, "")),
        "layout_id": _plain(getattr(inner, "layout_id", None)),
        "style_id": _plain(getattr(inner, "style_id", None)),
        "trace": trace,
        **({"trace_quat": quats} if quats else {}),
        **{probe.name: probe.result() for probe in probes},
        **({} if plan is None else {"plan": plan.result()}),
    }
    return record


def run_cell(
    task: str, condition: str, indices: list[int], policy: Callable[[dict], np.ndarray], base_seed: int,
    n_act: int, out_jsonl: Path, video_dir: Path | None = None, videos_per_cell: int = 3,
    horizon: int | None = None, probe_names: Sequence[str] = (), plan_settings: dict | None = None,
    record_states: int = 0, state_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Episodes `indices` of one (task, condition) cell; each record is appended to `out_jsonl` as it finishes.

    `plan_settings` ({stats, mode, given, shift_m}) gives the policy the ground-truth plan
    (affordance_vla.sim.rc365_plan_feed; with `source: predicted` and `preds` the plan of a learned map, AFFO-60);
    with `record_states` N the first N episodes of the cell also write their simulator states under `state_dir`.
    """
    env = make_env(task, condition)
    probes = make_probes(probe_names, env, task)
    feed = recorder = None
    if plan_settings:
        from affordance_vla.sim.rc365_plan_feed import PlanFeed, StateRecorder

        args = (plan_settings["stats"], task, plan_settings["mode"], plan_settings["given"], plan_settings["shift_m"])
        if plan_settings.get("source") == "predicted":  # AFFO-60: the plan from a learned map's record
            from affordance_vla.sim.rc365_plan_feed_pred import PredictedPlanFeed

            feed = PredictedPlanFeed(*args, plan_settings["preds"])
        else:
            feed = PlanFeed(*args, plan_settings.get("record_pose", False))  # AFFO-59: record_pose
        recorder = StateRecorder(state_dir) if record_states and state_dir else None
    horizon = horizon or task_horizon(task)
    records = []
    try:
        for index in indices:
            video = video_dir / f"{task}_{condition}_{index:03d}.mp4" if video_dir and index < videos_per_cell else None
            record = run_episode(env, policy, episode_seed(base_seed, task, index), horizon, n_act, video, probes,
                                 feed, recorder if recorder and index < record_states else None)
            record |= {"task": task, "condition": condition, "index": index}
            if plan_settings:
                record["plan_given"] = plan_settings["given"]
                if recorder and index < record_states:
                    recorder.save(f"{task}_{condition}_{plan_settings['given']}_{index:03d}", record, feed.queries)
            records.append(record)
            with out_jsonl.open("a") as handle:
                handle.write(record_line(record) + "\n")
    finally:
        env.close()
    return records
