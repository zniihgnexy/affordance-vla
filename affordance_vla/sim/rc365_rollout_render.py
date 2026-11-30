"""Show a recorded RoboCasa365 rollout with the plan it was given drawn in: offscreen into a video or a still (what the
agent checks, no window), or in the MuJoCo viewer (for the project lead's own screen). The scene, the offscreen render
and the label geoms are those of `rc365_shot` (the same code as the stills of a demonstration); the video is written
with `closed_loop.write_video`. Every frame is a recorded state; no policy runs."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from affordance_vla.sim import rc365_rollout_draw as rdraw
from affordance_vla.sim import rc365_shot as shot
from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.closed_loop import write_video
from affordance_vla.sim.rc365_rollout import CLOSE, Rollout, narration

WIDE_CAMERA = "robot0_agentview_left"
DEFAULT_APPROACH = np.array([1.0, 0.0, 0.0])


def open_env(root: Path, task: str, splits: tuple[str, ...], offscreen: bool):
    """The task's environment, built from the first of `splits` that has a bundle (only its arguments are used)."""
    for split in splits:
        try:
            return rc.make_env(rc.dataset_dir(root, task, split), offscreen=offscreen)
        except FileNotFoundError:
            continue
    raise SystemExit(f"no demonstration bundle of {task} under {root} (needed for the environment's arguments)")


def _overlays(env, rollout: Rollout, episode: dict) -> list[rdraw.Overlay]:
    """The drawing of every recorded step (needs the state of each step to know the base rotation)."""
    queries = rollout.info.get("plan_queries", [])
    shift = np.asarray((rollout.info.get("plan") or {}).get("shift", [0, 0, 0]), dtype=float)
    out = []
    for step, state in enumerate(episode["states"]):
        rc.set_state(env, state)
        out.append(rdraw.overlay_at(queries, step, shift, rdraw.base_rotation(env)))
    return out


def _aim_close_camera(env, episode: dict, overlays: list[rdraw.Overlay], picture: dict) -> dict | None:
    """Aim the free camera at the first plan contact from a side the robot and kitchen leave open and return its pose
    (distance, azimuth, elevation); None when every side is blocked or there is no plan."""
    first = next((k for k, o in enumerate(overlays) if o.contact is not None), None)
    if first is None:
        return None
    rc.set_state(env, episode["states"][first])
    ov = overlays[first]
    approach = DEFAULT_APPROACH if ov.approach is None else ov.approach
    if not shot._aim_free_camera(env, _Target(ov.contact), approach, picture):
        return None
    cam = env.sim._render_context_offscreen.cam
    return dict(distance=float(cam.distance), azimuth=float(cam.azimuth), elevation=float(cam.elevation))


class _Target:  # what `_aim_free_camera` reads of a drawing
    def __init__(self, contact: np.ndarray) -> None:
        self.contact = contact


def _point_free_camera(env, pose: dict, contact: np.ndarray) -> None:
    """Put the free camera back on its pose, looking at `contact` (a named-camera render makes it a fixed one)."""
    import mujoco

    cam = env.sim._render_context_offscreen.cam
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = contact
    cam.distance, cam.azimuth, cam.elevation = pose["distance"], pose["azimuth"], pose["elevation"]


def frame_at(env, episode: dict, step: int, overlay: rdraw.Overlay, pose: dict | None, picture: dict, size: int,
             text: str):
    """One picture: the wide camera next to the close-up of the plan's contact (free camera; the robot's own camera when
    every free side is blocked; after the plan has ended it stays on the last contact), with a caption."""
    wide = shot.render(env, step, episode, overlay, WIDE_CAMERA, (size, size))
    if pose is not None:
        _point_free_camera(env, pose, overlay.contact if overlay.contact is not None else pose["last"])
        pose["last"] = overlay.contact if overlay.contact is not None else pose["last"]
    camera = None if pose is not None else picture["fallback_camera"]
    close = shot.render(env, step, episode, overlay, camera, (size, size))
    return shot.caption(np.concatenate([wide, close], axis=1), text)


def status_text(rollout: Rollout, actions: np.ndarray, step: int) -> str:
    info, closed = rollout.info, bool(len(actions) and step < len(actions) and actions[step, CLOSE] > 0)
    won = info.get("first_success_step") is not None and step >= info["first_success_step"]
    fake = " [FAKE, no policy]" if info.get("fake") else ""
    return (f"{rollout.task} ep{rollout.index} plan:{rollout.given} step {step} grip:{'closed' if closed else 'open'}"
            f"{' SUCCESS' if won else ''}{fake}")


def keyframes(rollout: Rollout, n_steps: int) -> list[int]:
    """Start, first plan, the step the plan ends, success (or the last step): four stills tell the story."""
    queries = rollout.info.get("plan_queries", [])
    planned = [q["step"] for q in queries if np.asarray(q["plan"])[rdraw.PLAN_SLICES["kind"]].any()]
    ended = [q["step"] for q in queries if q["step"] > (planned[0] if planned else 0)
             and not np.asarray(q["plan"])[rdraw.PLAN_SLICES["kind"]].any()]
    win = rollout.info.get("first_success_step")
    picks = [0, planned[0] if planned else 0, ended[0] if ended else n_steps // 2,
             win if win is not None else n_steps - 1]
    return sorted({int(np.clip(k, 0, n_steps - 1)) for k in picks})


def render_offscreen(env, rollout: Rollout, episode: dict, out: Path, picture: dict, size: int,
                     every: int) -> list[str]:
    """Write a video (`.mp4`) or a still strip (`.png` / `.jpg`) of the rollout; returns the narration lines."""
    rc.reset_to_episode(env, episode)
    overlays = _overlays(env, rollout, episode)
    pose = _aim_close_camera(env, episode, overlays, picture)
    free = pose is not None
    if free:
        pose["last"] = next(o.contact for o in overlays if o.contact is not None)
    actions = episode["actions"]
    steps = (keyframes(rollout, len(episode["states"])) if out.suffix.lower() in (".png", ".jpg", ".jpeg")
             else list(range(0, len(episode["states"]), every)))
    frames = np.stack([frame_at(env, episode, k, overlays[k], pose, picture, size, status_text(rollout, actions, k))
                       for k in steps])
    if out.suffix.lower() == ".mp4":
        write_video(frames, out, fps=max(1, 20 // every))
    else:
        import cv2

        out.parent.mkdir(parents=True, exist_ok=True)
        strip = np.concatenate(list(frames), axis=0)
        cv2.imwrite(str(out), strip[..., ::-1])
    return [f"[{'video' if out.suffix.lower() == '.mp4' else 'still'}] {out}: {len(frames)} frames"
            + ("" if free else " (the close-up is the robot's camera: every free-camera side is blocked)")]


def play_window(env, rollout: Rollout, episode: dict, view, hold: bool) -> None:
    """The rollout in the MuJoCo viewer, narrated in the terminal; the plan's drawing changes as the queries do."""
    rc.reset_to_episode(env, episode)
    overlays = _overlays(env, rollout, episode)
    events = iter(narration(rollout, episode["actions"]))
    pending = next(events, None)
    for step, state in enumerate(episode["states"]):
        rc.set_state(env, state)
        while pending is not None and pending[0] <= step:
            print(f"  step {pending[0]:4d}: {pending[1]}", flush=True)
            pending = next(events, None)
        if not view.show(env, overlays[step].markers, overlays[step].lines):
            return
    if hold and view.is_open:
        view.hold(*(overlays[-1].markers, overlays[-1].lines))
