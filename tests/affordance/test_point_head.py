"""AFFO-72 (S5-3): the point cloud, the point head, its loss and the decoder (CPU, synthetic data)."""

from __future__ import annotations

import json

import numpy as np
import torch

from affordance_vla.affordance import point_cloud as pc
from affordance_vla.affordance.point_data import CENTRE, SCALE, rot_z, rotate_sym6
from affordance_vla.affordance.point_decode import decode_frame, find_candidates, frame_record, top_line
from affordance_vla.affordance.point_head import PointHead, count_parameters
from affordance_vla.affordance.point_loss import point_loss
from affordance_vla.affordance.schema import sym6
from affordance_vla.sim.s5_3_frames import pre_contact_steps

CFG = {"n": 512, "voxels_m": [0.01, 0.02, 0.05], "crop_min": [-0.3, -0.9, 0.05], "crop_max": [1.0, 0.9, 1.3], "seed": 0}


def frame(h: int = 64) -> dict:
    """Two cameras looking at a wall 0.6 m in front (x forward), camera frame: z forward."""
    K = np.array([[60.0, 0, h / 2], [0, 60.0, h / 2], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)  # camera z -> base x, camera x -> base -y
    T[:3, 3] = [0.0, 0.0, 0.7]
    depth = np.full((2, h, h), 0.6, np.float32)
    depth[1, :, : h // 2] = 0.0  # a hole in the second view
    rgb = np.random.default_rng(0).integers(0, 255, (2, h, h, 3), dtype=np.uint8)
    return {"rgb": rgb, "depth": depth, "K": np.stack([K, K]), "T": np.stack([T, T])}


def test_sample_points_is_deterministic_and_has_n_points():
    a, b = pc.sample_points(frame(), CFG, 3), pc.sample_points(frame(), CFG, 3)
    assert a["xyz"].shape == (512, 3) and np.array_equal(a["xyz"], b["xyz"])
    assert np.allclose(a["xyz"][:, 0], 0.6, atol=1e-4)  # the wall


def test_sample_points_pads_when_the_scene_has_fewer_voxels_than_n():
    ps = pc.sample_points(frame(), {**CFG, "n": 100000, "voxels_m": [0.3]}, 0)
    assert ps["pad"].any() and len(ps["xyz"]) == 100000 and ps["voxel_m"] == 0.3


def test_cell_index_matches_the_pixel():
    ps = pc.sample_points(frame(64), CFG, 0)
    v, (r, c) = ps["view"].astype(int), ps["pix"].astype(int).T
    assert np.array_equal(ps["cell"], v * 256 + (r // 4) * 16 + c // 4)


def test_normals_of_a_wall_point_to_the_camera():
    ps = pc.sample_points(frame(), CFG, 0)
    ok = np.linalg.norm(ps["normal"], axis=1) > 0
    assert ok.mean() > 0.8 and np.allclose(ps["normal"][ok][:, 0], -1.0, atol=1e-3)


def test_head_shapes_parameters_and_no_vlm_variant():
    for vlm_dim in (0, 32):
        m = PointHead(16, vlm_dim, width=16, feat_proj=8, text_proj=8, k=4, centres=(64, 16))
        n = 256
        out = m(
            torch.randn(2, n, 3),
            torch.randn(2, n, 6),
            torch.randn(2, n, vlm_dim) if vlm_dim else None,
            torch.randn(2, 16),
        )
        assert {k: tuple(v.shape) for k, v in out.items()} == {
            "score": (2, n),
            "dir": (2, n, 6),
            "appr": (2, n, 3),
            "sel": (2, n),
        }
    assert count_parameters(PointHead(2560, 1024)) < 5_000_000


def test_rotate_sym6_matches_rotating_the_line():
    line = torch.tensor([[[0.6, 0.0, 0.8]]], dtype=torch.float32)
    rot = rot_z(np.array([30.0]))
    d6 = torch.from_numpy(sym6(line.numpy()[0])).float()[None]
    want = torch.from_numpy(sym6((rot[0] @ line[0, 0]).numpy()[None])).float()[None]
    assert torch.allclose(rotate_sym6(d6, rot), want, atol=1e-6)


def batch(n: int = 64) -> dict:
    g = torch.Generator().manual_seed(0)
    inst = torch.zeros(2, n, dtype=torch.int16)
    inst[:, :8] = 1
    score = torch.zeros(2, n)
    score[:, :8] = 0.9
    d6 = torch.zeros(2, n, 6)
    d6[..., 0] = 1.0
    return {
        "score": score,
        "inst": inst,
        "pad": torch.zeros(2, n, dtype=torch.bool),
        "dir6": d6,
        "appr": torch.tensor([0.0, 0.0, 1.0]).expand(2, n, 3).clone(),
        "n": n,
        "g": g,
    }


def test_loss_is_finite_and_a_few_steps_reduce_it():
    b = batch()
    w = {"score": 1.0, "sel": 0.3, "sel_ce": 0.15, "dir": 2.0, "appr": 1.0}
    m = PointHead(4, 0, width=16, feat_proj=8, text_proj=8, k=4, centres=(32, 8))
    xyz, attr, text = torch.randn(2, 64, 3), torch.randn(2, 64, 6), torch.randn(2, 4)
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    first = last = None
    for _ in range(25):
        loss, parts = point_loss(m(xyz, attr, None, text), b, w, 9.0, 0.5)
        opt.zero_grad(), loss.backward(), opt.step()
        first = first or float(loss)
        last = float(loss)
    assert np.isfinite(first) and last < first


def test_pre_contact_steps_include_both_ends_and_the_main_step():
    s = pre_contact_steps(100, 8, (37,))
    assert s[0] == 0 and s[-1] == 100 and 37 in s and len(s) == 9 and s == sorted(set(s))
    assert pre_contact_steps(3, 8) == [0, 1, 2, 3]


def blob_outputs(n: int = 400):
    rng = np.random.default_rng(1)
    xyz = rng.uniform(0, 0.5, (n, 3))
    xyz[:30] = np.array([0.2, 0.1, 0.3]) + rng.normal(0, 0.004, (30, 3))  # blob A: high score, instruction's pick
    xyz[30:60] = np.array([0.4, -0.3, 0.3]) + rng.normal(0, 0.004, (30, 3))  # blob B: high score, not the pick
    score, sel = np.full(n, -6.0), np.full(n, -6.0)
    score[:30], score[30:60] = 3.0, 4.0
    sel[:30] = 3.0
    d6 = np.tile(sym6(np.array([1.0, 0, 0])), (n, 1))
    appr = np.tile([0.0, 0.0, -1.0], (n, 1))
    return {"score": score, "sel": sel, "dir": d6, "appr": appr}, xyz


CD = {"region_fraction": 0.8, "region_radius_m": 0.03, "peak_min": 0.3, "max_candidates": 6, "nms_m": 0.08}


def test_decode_finds_two_blobs_and_the_instruction_picks_one():
    out, xyz = blob_outputs()
    cands, sel, log = decode_frame(out, xyz, np.zeros(len(xyz), bool), CD)
    assert len(cands) == 2 and sel.max() > 0.9 and sel.min() < 0.1
    rec = frame_record(cands, sel, log, {})
    g = rec.grasp(rec.selected)
    assert np.linalg.norm(np.array(g.point) - [0.2, 0.1, 0.3]) < 0.02  # blob A, snapped to an observed point
    assert abs(np.dot(g.closing, g.approach)) < 1e-6 and abs(abs(g.closing[0]) - 1) < 1e-6
    assert rec.meta["label_source"] == "pred:pointmap" and set(rec.provenance.values()) == {"pred:pointmap"}


def test_decode_ignores_padded_points_and_returns_none_without_candidates():
    out, xyz = blob_outputs()
    pad = np.zeros(len(xyz), bool)
    pad[:60] = True
    cands, sel, log = decode_frame(out, xyz, pad, CD)
    assert cands == [] and frame_record(cands, sel, log, {}) is None
    assert find_candidates(xyz, np.zeros(len(xyz)), CD) == []


def test_top_line_is_the_dominant_axis():
    d6 = np.stack([sym6(np.array([0.0, 1.0, 0.0]))] * 5)
    assert abs(abs(top_line(d6)[1]) - 1) < 1e-9


def test_crop_constants_are_the_model_normalisation():
    assert CENTRE.shape == (3,) and SCALE == 0.5


def test_batch_gives_each_point_the_feature_of_its_patch(tmp_path):
    """The VLM feature of a point is `feats[frame].reshape(512, D)[cell]`, as the training step expects."""
    from affordance_vla.affordance.point_data import ARRAYS, PointData

    n_frames, n, d = 3, 20, 8
    rng = np.random.default_rng(0)
    shapes = {"xyz": (3,), "rgb": (3,), "normal": (3,), "dir6": (6,), "appr": (3,)}
    for k, dt in ARRAYS.items():
        shape = (n_frames, n, *shapes.get(k, ()))
        arr = rng.integers(0, 512, shape) if k == "cell" else rng.normal(size=shape)
        np.save(tmp_path / f"{k}.npy", arr.astype(dt))
    feats = rng.normal(size=(n_frames, 2, 256, d)).astype(np.float16)
    np.save(tmp_path / "feats.npy", feats)
    np.save(tmp_path / "text.npy", rng.normal(size=(1, 5)).astype(np.float32))
    (tmp_path / "frames.json").write_text(json.dumps([{"text": 0}] * n_frames))
    data = PointData(tmp_path)
    b = data.batch([2, 0], "cpu", vlm=True)
    for row, frame in enumerate((0, 2)):  # the batch is in index order
        want = feats[frame].reshape(512, d)[np.load(tmp_path / "cell.npy")[frame].astype(int)]
        assert np.array_equal(b["vlm"][row].numpy(), want.astype(np.float32))
