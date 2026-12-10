"""AFFO-72 (S5-3) acceptance 3: a prediction reads no simulator instance information.

The prediction script reads a frame only through `s5_bench.load_inputs` (images, depth, intrinsics, extrinsics, the
instruction, the S2-1 base pose). Checked three ways: (1) a frame file whose every non-input key is poisoned gives the
point set without a KeyError and with identical points; (2) the prediction script and the modules in its path never
name an instance field, never open `truth/` and never call `load_frame`; (3) `load_inputs` returns only the allowed
keys.
"""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from affordance_vla.affordance import point_cloud as pc
from affordance_vla.affordance import s5_bench as bench

REPO = Path(__file__).resolve().parents[2]
PREDICT_PATH = [
    "scripts/affordance/s5_3_predict.py",
    "affordance_vla/affordance/point_cloud.py",
    "affordance_vla/affordance/point_decode.py",
    "affordance_vla/affordance/point_head.py",
    "affordance_vla/affordance/point_train.py",
]
ALLOWED = {*bench.VIEW_KEYS, "s21_R", "s21_t", "lang", "frame_sha", "cell", "index", "seed"}
CFG = {"n": 256, "voxels_m": [0.02, 0.05], "crop_min": [-0.3, -0.9, 0.05], "crop_max": [1.0, 0.9, 1.3], "seed": 0}


def write_frame(path: Path, poison: bool) -> None:
    h = 32
    K = np.array([[30.0, 0, h / 2], [0, 30.0, h / 2], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    T[:3, 3] = [0.0, 0.0, 0.7]
    keys = {
        "rgb": np.random.default_rng(0).integers(0, 255, (2, h, h, 3), dtype=np.uint8),
        "depth": np.full((2, h, h), 0.6, np.float32),
        "K": np.stack([K, K]),
        "T": np.stack([T, T]),
        "s21_R": np.eye(3),
        "s21_t": np.zeros(3),
        "lang": np.array("pick the mug"),
        "frame_sha": np.array("0" * 64),
        "cell": np.array("M_tall_thin"),
        "index": np.array(0),
        "seed": np.array(1),
    }
    for k in bench.NOT_INPUTS:  # everything a prediction must not see
        keys[k] = np.array("POISON") if poison else np.zeros((2, h, h), np.int32)
    keys["truth_record"] = np.array("POISON" if poison else "{}")
    np.savez(path, **keys)


def test_poisoned_non_input_keys_change_nothing(tmp_path):
    write_frame(tmp_path / "a.npz", poison=False)
    write_frame(tmp_path / "b.npz", poison=True)
    a, b = bench.load_inputs(tmp_path / "a.npz"), bench.load_inputs(tmp_path / "b.npz")
    pa, pb = pc.sample_points(a, CFG, 0), pc.sample_points(b, CFG, 0)
    assert all(np.array_equal(pa[k], pb[k]) for k in pa if isinstance(pa[k], np.ndarray))


def test_load_inputs_returns_only_the_allowed_keys(tmp_path):
    write_frame(tmp_path / "a.npz", poison=True)
    assert set(bench.load_inputs(tmp_path / "a.npz")) == ALLOWED
    assert not ALLOWED & set(bench.NOT_INPUTS)


def test_the_prediction_path_never_names_instance_information():
    forbidden = set(bench.NOT_INPUTS)
    for rel in PREDICT_PATH:
        tree = ast.parse((REPO / rel).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                assert node.value not in forbidden, (rel, node.value)
                assert "truth" not in node.value.split("/"), (rel, node.value)
            if isinstance(node, (ast.Name, ast.Attribute)):
                name = node.id if isinstance(node, ast.Name) else node.attr
                assert name != "load_frame", (rel, "reads every key of a frame")
