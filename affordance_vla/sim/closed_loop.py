"""A closed-loop episode that never opens a window: controller -> simulator -> offscreen camera frames.

One runner for LIBERO and RoboCasa365. The caller has reset the simulator and hands over the first observation and
three small functions (`step`, `success`, optionally a camera); the controller looks at the observation and returns
the next action, until it says it is finished or the step limit is reached. Nothing is replayed: every action is
computed from the state the previous action produced.

Frames come from MuJoCo's own `mujoco.Renderer` (CGL on macOS, EGL/OSMesa elsewhere), which needs neither a
window nor `mjpython`; robosuite's built-in offscreen renderer is not used (it has no context when the simulator is
built without cameras). Build the camera after the episode's reset: LIBERO rebuilds its MuJoCo model at every reset.

A controller is any object with `act(obs) -> action`, a bool `finished` and a `phase` label (what it is doing now).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np


class Controller(Protocol):
    finished: bool
    phase: str

    def act(self, obs: dict) -> np.ndarray: ...


@dataclass(frozen=True)
class Episode:
    success: bool  # the task's own goal check, after the settling steps
    steps: int  # steps taken by the controller (the settling steps are not counted)
    phases: tuple[tuple[str, int], ...]  # (phase, first step), in order
    frames: np.ndarray | None  # (N, H, W, 3) uint8, one every `frame_every` steps
    extras: dict = field(default_factory=dict)


class HeadlessCamera:
    """Offscreen frames of one named camera of a running simulator (`sim`: a robosuite MjSim)."""

    def __init__(self, sim, camera: str = "agentview", height: int = 256, width: int = 256) -> None:
        import mujoco

        self.sim, self.camera = sim, camera
        self.renderer = mujoco.Renderer(sim.model._model, height, width)

    def frame(self) -> np.ndarray:
        self.renderer.update_scene(self.sim.data._data, camera=self.camera)
        return self.renderer.render().copy()

    def close(self) -> None:
        self.renderer.close()


def run_closed_loop(controller: Controller, obs: dict, step: Callable[[np.ndarray], dict],
                    success: Callable[[], bool], camera: HeadlessCamera | None = None, max_steps: int = 400,
                    frame_every: int = 2, settle_action: np.ndarray | None = None, settle_steps: int = 0,
                    on_step: Callable[[int, dict], None] | None = None) -> Episode:
    """Run `controller` until it is finished or `max_steps` actions were taken, then `settle_steps` idle steps.

    `step(action)` executes the action and returns the next observation; `success()` is the task's goal check, asked
    once at the end. `on_step(i, obs)` sees each observation before the controller does (for extra records).
    """
    frames: list[np.ndarray] = []
    phases: list[tuple[str, int]] = []
    taken = 0
    if camera is not None:
        frames.append(camera.frame())
    while taken < max_steps and not controller.finished:
        if on_step is not None:
            on_step(taken, obs)
        action = controller.act(obs)
        if not phases or phases[-1][0] != controller.phase:
            phases.append((controller.phase, taken))
        obs = step(action)
        taken += 1
        if camera is not None and taken % frame_every == 0:
            frames.append(camera.frame())
    for i in range(settle_steps):
        obs = step(settle_action)
        if camera is not None and (taken + i + 1) % frame_every == 0:
            frames.append(camera.frame())
    return Episode(bool(success()), taken, tuple(phases), np.stack(frames) if frames else None)


def write_video(frames: np.ndarray, path: Path | str, fps: int = 10, label: str | None = None) -> Path:
    """An H.264 mp4 of the frames (imageio-ffmpeg); `label` is written in the top-left corner of every frame."""
    import imageio.v2 as imageio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(path), fps=fps, codec="libx264", quality=6, macro_block_size=1) as writer:
        for frame in frames:
            writer.append_data(labelled(frame, label) if label else frame)
    return path


def labelled(frame: np.ndarray, text: str) -> np.ndarray:
    import cv2

    out = np.ascontiguousarray(frame).copy()
    cv2.putText(out, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(out, text, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def tile_frames(clips: list[np.ndarray], labels: list[str]) -> np.ndarray:
    """Clips side by side as one clip; shorter ones hold their last frame."""
    length = max(len(clip) for clip in clips)
    padded = [np.concatenate([clip, np.repeat(clip[-1:], length - len(clip), axis=0)]) for clip in clips]
    return np.concatenate([np.stack([labelled(f, label) for f in clip]) for clip, label in zip(padded, labels)],
                          axis=2)
