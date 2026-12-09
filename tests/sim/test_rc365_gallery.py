"""AFFO-62: the per-episode gallery record (fake simulator, fake camera maths, fake video writer)."""
from __future__ import annotations

import json
import sys
import types

import numpy as np

from affordance_vla.sim import rc365_gallery as rg


class FakeModel:
    nbody = 3

    def body_name2id(self, name):
        return {"gripper0_right_finger_joint1_tip": 1, "gripper0_right_finger_joint2_tip": 2}[name]

    def body_id2name(self, i):
        return ["world", "t1", "t2"][i]


class FakeSim:
    def __init__(self):
        self.model = FakeModel()
        self.data = types.SimpleNamespace(body_xpos=np.array([[0, 0, 0], [1, 0, 0], [3, 0, 0.0]]),
                                          body_xquat=np.tile([1.0, 0, 0, 0], (3, 1)))


class FakeInner:
    def __init__(self):
        self.sim = FakeSim()
        self.obj_body_id = {"obj": 1}


class FakeVenv:
    raw = FakeInner()


class FakeWriter:
    frames: list = []

    def __init__(self, path):
        self.path = path

    def append_data(self, frame):
        FakeWriter.frames.append((self.path.name, frame.shape))

    def close(self):
        self.path.write_bytes(b"mp4")


def obs(step: int) -> dict:
    frame = np.zeros((256, 256, 3), np.uint8)
    return {"state.gripper_qpos": np.array([0.04, 0.04]), "state.base_position": np.array([1.0, 2.0, 0.0]),
            "state.base_rotation": np.array([0, 0, 0, 1.0]), "video.robot0_agentview_left": frame,
            "video.robot0_agentview_right": frame}


def test_recorder_writes_tracks_chunks_and_summary_and_returns_a_relative_path(tmp_path, monkeypatch) -> None:
    camera = types.ModuleType("robosuite.utils.camera_utils")
    camera.get_camera_transform_matrix = lambda sim, name, h, w: np.eye(4)
    monkeypatch.setitem(sys.modules, "robosuite", types.ModuleType("robosuite"))
    monkeypatch.setitem(sys.modules, "robosuite.utils", types.ModuleType("robosuite.utils"))
    monkeypatch.setitem(sys.modules, "robosuite.utils.camera_utils", camera)
    import imageio.v2 as imageio

    monkeypatch.setattr(imageio, "get_writer", lambda path, **kw: FakeWriter(__import__("pathlib").Path(path)))

    rec = rg.GalleryRecorder(tmp_path, "CoffeeSetupMug", "M_seen", every=2)
    rec.begin(7)
    rec.on_reset(FakeVenv(), 123, obs(0))
    policy = rg.RecordingPolicy(lambda example: np.ones((16, 12)), rec)
    assert policy({}).shape == (16, 12)
    for _ in range(4):
        rec.on_step(FakeVenv(), obs(0))
    record = {"seed": 123, "success": True, "first_success_step": 4, "steps": 4, "horizon": 600, "lang": "x"}
    relative = rec.finish(record, {"variant": "M_seen"})

    assert relative == "M_seen/CoffeeSetupMug_007"
    track = np.load(tmp_path / relative / "track.npz")
    assert track["eef"].shape == (5, 3) and np.allclose(track["eef"][0], [2, 0, 0])      # centre of the two finger tips
    assert track["part"].shape == (5, 7) and list(track["frame_step"]) == [0, 2, 4]
    assert track["cam_left"].shape == (3, 4, 4)
    chunks = np.load(tmp_path / relative / "chunks.npz")
    assert list(chunks["step"]) == [0] and chunks["actions"].shape == (1, 16, 12)
    info = json.loads((tmp_path / relative / "episode.json").read_text())
    assert info["built"] == {"variant": "M_seen"} and info["index"] == 7 and info["success"] is True
    assert (tmp_path / relative / "left.mp4").exists() and (tmp_path / relative / "right.mp4").exists()
