"""What an evaluation episode leaves behind so that it can be drawn later (AFFO-62, the failure gallery).

Per episode a folder `<out>/<cell>/<task>_<index:03d>/` with
  left.mp4, right.mp4   the two agent-view cameras, one frame per `every` environment steps (256 x 256)
  track.npz             per environment step: `eef` (gripper centre, world, m), `opening` (gripper opening), `part`
                        (world position + quaternion of the manipulated object, or of the drawer's handle), `base_pos`,
                        `base_rot`; per recorded frame: `frame_step` and `cam_left`, `cam_right` (4 x 4 world-to-pixel
                        matrices at that moment; the cameras ride on the robot base)
  chunks.npz            per policy query: `step` and `actions` (16 x 12, un-normalised, as the server returned them)
  episode.json          seed, task, cell, what was built (instance, scale, handle), success, first success step
The same seed rebuilds the same kitchen, so a later run (another policy, stage 5) can be drawn next to it.
Attach `GalleryRecorder` to a `VariantEnv`; wrap the policy in `RecordingPolicy`.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

CAMERAS = {"left": "robot0_agentview_left", "right": "robot0_agentview_right"}
FINGER_TIPS = ("gripper0_right_finger_joint1_tip", "gripper0_right_finger_joint2_tip")
SIZE = 256
FPS = 10


def part_body(inner: Any, task: str) -> int | None:
    """Body id of the part the task moves: the object `obj`, or the target drawer's handle."""
    model = inner.sim.model
    if hasattr(inner, "obj_body_id") and "obj" in inner.obj_body_id:
        return int(inner.obj_body_id["obj"])
    drawer = getattr(inner, "drawer", None)
    if drawer is None:
        return None
    prefix = drawer.naming_prefix
    for body in range(model.nbody):
        name = model.body_id2name(body) or ""
        if name.startswith(prefix) and "handle" in name and name.endswith("_main"):
            return body
    return None


class GalleryRecorder:
    def __init__(self, out_dir: Path, task: str, cell: str, every: int = 2) -> None:
        self.root, self.task, self.cell, self.every = Path(out_dir), task, cell, every
        self.folder: Path | None = None
        self._writers: dict[str, Any] = {}

    # --- hooks called by VariantEnv -------------------------------------------------------------------------------
    def on_reset(self, venv: Any, seed: int, obs: dict) -> None:
        self.close()
        self.seed, self.step = seed, 0
        self.eef, self.opening, self.part, self.base_pos, self.base_rot = [], [], [], [], []
        self.frame_step, self.cams = [], {"left": [], "right": []}
        self.chunk_step, self.chunk_actions = [], []
        self.inner = venv.raw
        self.body = part_body(self.inner, self.task)
        self.tips = [self.inner.sim.model.body_name2id(name) for name in FINGER_TIPS]
        self._observe(obs)

    def on_step(self, venv: Any, obs: dict) -> None:
        self.step += 1
        self._observe(obs)

    def on_chunk(self, actions: np.ndarray) -> None:
        self.chunk_step.append(self.step)
        self.chunk_actions.append(np.asarray(actions, dtype=np.float32))

    # --- recording ---------------------------------------------------------------------------------------------
    def _observe(self, obs: dict) -> None:
        sim = self.inner.sim
        self.eef.append(np.mean([sim.data.body_xpos[t] for t in self.tips], axis=0))
        self.opening.append(float(obs["state.gripper_qpos"][0]))
        self.base_pos.append(np.asarray(obs["state.base_position"], dtype=np.float64))
        self.base_rot.append(np.asarray(obs["state.base_rotation"], dtype=np.float64))
        if self.body is not None:
            self.part.append(np.concatenate([sim.data.body_xpos[self.body], sim.data.body_xquat[self.body]]))
        if self.step % self.every:
            return
        from robosuite.utils.camera_utils import get_camera_transform_matrix

        self.frame_step.append(self.step)
        for key, camera in CAMERAS.items():
            self._writer(key).append_data(np.asarray(obs[f"video.{camera}"]))
            self.cams[key].append(get_camera_transform_matrix(sim, camera, SIZE, SIZE))

    def _writer(self, key: str) -> Any:
        if key not in self._writers:
            import imageio.v2 as imageio

            self.folder = self.root / self.cell / f"{self.task}_{self._index:03d}"
            self.folder.mkdir(parents=True, exist_ok=True)
            self._writers[key] = imageio.get_writer(self.folder / f"{key}.mp4", fps=FPS, codec="libx264", quality=6)
        return self._writers[key]

    _index = 0

    def begin(self, index: int) -> None:
        """Name the next episode (call before `reset`)."""
        self._index = index

    def close(self) -> None:
        for writer in self._writers.values():
            writer.close()
        self._writers = {}

    def finish(self, record: dict[str, Any], described: dict[str, Any]) -> str:
        """Write the arrays and `episode.json`; returns the folder relative to the output root."""
        self.close()
        assert self.folder is not None
        np.savez_compressed(
            self.folder / "track.npz", eef=np.array(self.eef), opening=np.array(self.opening),
            part=np.array(self.part), base_pos=np.array(self.base_pos), base_rot=np.array(self.base_rot),
            frame_step=np.array(self.frame_step), cam_left=np.array(self.cams["left"]),
            cam_right=np.array(self.cams["right"]),
        )
        np.savez_compressed(self.folder / "chunks.npz", step=np.array(self.chunk_step),
                            actions=np.array(self.chunk_actions))
        summary = {k: record[k] for k in ("seed", "success", "first_success_step", "steps", "horizon", "lang")}
        summary |= {"task": self.task, "cell": self.cell, "index": self._index, "built": described,
                    "frame_every": self.every, "fps": FPS}
        (self.folder / "episode.json").write_text(json.dumps(summary, indent=1, default=float))
        relative = str(self.folder.relative_to(self.root))
        self.folder = None
        return relative


class RecordingPolicy:
    """A policy callable that also hands every action chunk to the recorder."""

    def __init__(self, policy: Callable[[dict], np.ndarray], recorder: GalleryRecorder) -> None:
        self.policy, self.recorder = policy, recorder

    def __call__(self, example: dict) -> np.ndarray:
        chunk = self.policy(example)
        self.recorder.on_chunk(chunk)
        return chunk
