"""Drawing of recorded S4-0 episodes (AFFO-62, the failure gallery): key-frame strips with the executed gripper path,
the part's position and the action chunk of the moment on top of the camera frames, seen cell above the new cell.

Reads what `affordance_vla.sim.rc365_gallery` wrote (left.mp4 / right.mp4, track.npz, chunks.npz, episode.json).
Image coordinates: pixel = M @ [x, y, z, 1] (M = the recorded 4 x 4 world-to-pixel matrix), divided by its last
component; x to the right, y downward.

The action chunk is drawn as a path: the sum of the chunk's xyz actions, each step multiplied by CHUNK_METRES and
turned by the base's yaw, from the gripper centre. CHUNK_METRES was fitted on the 12 trial episodes (best yaw offset
5 degrees, correlation of the fitted and the executed 8-step displacement 0.26): the OSC controller follows a command
slowly and the fit is weak, so the path shows the direction and the relative size of the command, not where the
gripper will be. The raw chunk is in chunks.npz.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from affordance_vla.analysis.s4_0_gallery import MOMENTS, key_steps

CHUNK_METRES = 0.0046  # metres of gripper motion per unit of action x step, fitted on the trial (see above)
N_ACT = 8  # actions of a chunk that the evaluation executes before it asks again


def project(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    """(N, 3) world points to (N, 2) pixels with a 4 x 4 world-to-pixel matrix."""
    pts = np.asarray(points, dtype=float).reshape(-1, 3)
    homogeneous = np.c_[pts, np.ones(len(pts))] @ np.asarray(matrix, dtype=float).T
    return homogeneous[:, :2] / homogeneous[:, 2:3]


def base_yaw(quat_xyzw: np.ndarray) -> float:
    """Yaw (rad) of an (x, y, z, w) quaternion."""
    x, y, z, w = (float(v) for v in quat_xyzw)
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def chunk_path(eef: np.ndarray, yaw: float, actions: np.ndarray, metres: float = CHUNK_METRES) -> np.ndarray:
    """(n + 1, 3) world path of a chunk's xyz actions (16 x 12), starting at the gripper centre `eef`."""
    cos, sin = np.cos(yaw), np.sin(yaw)
    steps = np.asarray(actions, dtype=float)[:, :3] * metres
    world = np.c_[cos * steps[:, 0] - sin * steps[:, 1], sin * steps[:, 0] + cos * steps[:, 1], steps[:, 2]]
    return np.vstack([np.asarray(eef, dtype=float), np.asarray(eef, dtype=float) + np.cumsum(world, axis=0)])


def frame_index(frame_step: np.ndarray, step: int) -> int:
    """Index of the recorded frame nearest to environment step `step`."""
    return int(np.argmin(np.abs(np.asarray(frame_step) - step)))


def chunk_at(chunk_steps: np.ndarray, step: int) -> int | None:
    """Index of the policy query in force at `step` (the last one at or before it), or None before the first."""
    before = np.flatnonzero(np.asarray(chunk_steps) <= step)
    return int(before[-1]) if len(before) else None


class Episode:
    """One recorded episode folder."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.info = json.loads((self.folder / "episode.json").read_text())
        self.track = dict(np.load(self.folder / "track.npz"))
        self.chunks = dict(np.load(self.folder / "chunks.npz"))
        self._frames: dict[str, np.ndarray] = {}

    def frames(self, camera: str) -> np.ndarray:
        """(F, H, W, 3) uint8 frames of the camera ('left' or 'right')."""
        if camera not in self._frames:
            import imageio.v3 as iio

            self._frames[camera] = np.stack(list(iio.imiter(self.folder / f"{camera}.mp4")))
        return self._frames[camera]

    def moments(self) -> dict[str, int]:
        return key_steps(self.track["eef"], self.track["part"])

    def min_distance_cm(self) -> float:
        """Closest approach of the gripper centre to the part over the episode, in cm."""
        return float(np.linalg.norm(self.track["eef"] - self.track["part"][:, :3], axis=1).min() * 100)

    def distance_cm(self) -> np.ndarray:
        """Gripper centre to part (cm) per environment step (the part position stands for the true contact point)."""
        return np.linalg.norm(self.track["eef"] - self.track["part"][:, :3], axis=1) * 100

    def chunk_overlay(self, camera: str, query: int) -> dict[str, Any]:
        """The frame of policy query `query`, the executed path so far, the part and that query's action path."""
        step = int(self.chunks["step"][query])
        frame = frame_index(self.track["frame_step"], step)
        matrix = self.track[f"cam_{camera}"][frame]
        eef = self.track["eef"]
        path = chunk_path(eef[step], base_yaw(self.track["base_rot"][step]), self.chunks["actions"][query])
        return {"image": self.frames(camera)[frame], "step": step, "past": project(matrix, eef[: step + 1]),
                "part": project(matrix, self.track["part"][step: step + 1, :3])[0], "chunk": project(matrix, path)}

    def overlay(self, camera: str, step: int) -> dict[str, Any]:
        """Everything drawn on the frame of `step`: the image, the path so far / to come, the part, the chunk."""
        frame = frame_index(self.track["frame_step"], step)
        matrix = self.track[f"cam_{camera}"][frame]
        at = int(self.track["frame_step"][frame])
        eef, part = self.track["eef"], self.track["part"][:, :3]
        out = {"image": self.frames(camera)[frame], "step": at,
               "past": project(matrix, eef[: at + 1]), "future": project(matrix, eef[at:]),
               "part": project(matrix, part[at: at + 1])[0], "gripper": project(matrix, eef[at: at + 1])[0],
               "chunk": None}
        query = chunk_at(self.chunks["step"], at)
        if query is not None:
            yaw = base_yaw(self.track["base_rot"][int(self.chunks["step"][query])])
            start = eef[int(self.chunks["step"][query])]
            path = chunk_path(start, yaw, self.chunks["actions"][query])
            out["chunk"] = project(matrix, path)
            out["chunk_executed"] = N_ACT
        return out


def draw_overlay(ax, over: dict[str, Any]) -> None:
    """Paint one overlay dict on a matplotlib axis (gripper path cyan, part star, action chunk orange)."""
    ax.imshow(over["image"], extent=(0, 256, 256, 0))
    ax.plot(*over["future"].T, color="white", lw=0.8, ls=":", alpha=0.7)
    ax.plot(*over["past"].T, color="#ff7f0e", lw=1.6)
    if over["chunk"] is not None:
        chunk = over["chunk"]
        ax.plot(*chunk[: over["chunk_executed"] + 1].T, color="#1f77b4", lw=2.4, marker=".", ms=4)
        ax.plot(*chunk[over["chunk_executed"]:].T, color="#1f77b4", lw=1.2, ls="--")
    ax.plot(*over["part"], marker="*", color="#2ca02c", ms=11, mec="black", mew=0.6)
    ax.plot(*over["gripper"], marker="o", color="#ff7f0e", ms=5, mec="black", mew=0.6)
    ax.set_xlim(0, 256)
    ax.set_ylim(256, 0)
    ax.set_xticks([])
    ax.set_yticks([])


def what_of(episode: Episode) -> str:
    """The instance, or handle model, with the scale if it was changed (the part the cell varies)."""
    built = episode.info.get("built", {})
    what = built.get("handle") or built.get("instance") or built.get("objects", {}).get("obj", "")
    scale = built.get("object_scale") or built.get("handle_scale")
    if isinstance(scale, list) and len({round(x, 6) for x in scale}) > 1:
        what += " scale " + "x".join(f"{x:g}" for x in scale)
    return what


def label_of(episode: Episode, failure: str | None) -> str:
    """Short text naming what the episode is: cell, index, outcome and failure type, then instance / handle / scale."""
    outcome = "SUCCESS" if episode.info["success"] else f"FAIL ({failure})" if failure else "FAIL"
    return f"{episode.info['cell']} #{episode.info['index']:02d}  {outcome}\n{what_of(episode)}"


def pair_figure(rows: list[tuple[Episode, str | None]], camera: str = "left", title: str = ""):
    """A figure with one row per episode (seen first) and one column per moment (`MOMENTS`), English annotations."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(len(rows), len(MOMENTS), figsize=(3.0 * len(MOMENTS), 3.25 * len(rows)), squeeze=False)
    for r, (episode, failure) in enumerate(rows):
        steps = episode.moments()
        for c, moment in enumerate(MOMENTS):
            over = episode.overlay(camera, steps[moment])
            draw_overlay(axes[r, c], over)
            axes[r, c].set_title(f"{moment}  (step {over['step']})" if r == 0 else f"step {over['step']}", fontsize=8)
        axes[r, 0].text(4, 6, label_of(episode, failure), fontsize=6.5, va="top", color="black",
                        bbox={"facecolor": "white", "alpha": 0.85, "pad": 1.5, "lw": 0})
    handles = [Line2D([], [], color="#ff7f0e", lw=1.6, label="executed gripper path"),
               Line2D([], [], color="white", lw=1, ls=":", label="path still to come"),
               Line2D([], [], color="#1f77b4", lw=1.8, label="action chunk (xyz, scaled; first 8 steps solid)"),
               Line2D([], [], marker="*", color="#2ca02c", mec="black", ls="", label="manipulated part (true pos.)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=7, frameon=False)
    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    return fig
