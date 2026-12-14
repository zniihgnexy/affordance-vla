"""AFFO-72 (S5-3): the review pages draw from synthetic data and the round selection follows its written rule."""

from __future__ import annotations

import json

import numpy as np

from affordance_vla.affordance import point_cloud as pc
from affordance_vla.affordance.point_decode import decode_frame, frame_record
from affordance_vla.viz import point_pages as pg
from affordance_vla.viz import point_panels as pp

CFG = {"n": 2048, "voxels_m": [0.01, 0.02, 0.05], "crop_min": [-0.3, -0.9, 0.05], "crop_max": [1, 0.9, 1.3], "seed": 0}
DEC = {"region_fraction": 0.8, "region_radius_m": 0.03, "peak_min": 0.3, "max_candidates": 6, "nms_m": 0.08}
CONTACT = np.array([0.6, 0.0, 0.7])


def synthetic_page(tmp_name: str = "M_tall_thin_000") -> pp.PageData:
    h = 64
    K = np.array([[60.0, 0, h / 2], [0, 60.0, h / 2], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
    T[:3, 3] = [0.0, 0.0, 0.7]
    frame = {
        "rgb": np.random.default_rng(0).integers(0, 255, (2, h, h, 3), dtype=np.uint8),
        "depth": np.full((2, h, h), 0.6, np.float32),
        "K": np.stack([K, K]),
        "T": np.stack([T, T]),
        "target_mask": np.zeros((2, h, h), bool),
        "lang": "pick the mug",
        "truth_record": json.dumps(
            {"grasps": [{"point": CONTACT.tolist(), "closing": [0, 1, 0], "approach": [1, 0, 0]}]}
        ),
    }
    frame["target_mask"][:, 28:36, 28:36] = True
    ps = pc.sample_points(frame, CFG, 0)
    d = np.linalg.norm(ps["xyz"] - CONTACT, axis=1)
    score = np.where(d < 0.04, 4.0, -4.0).astype(np.float32)
    d6 = np.tile(np.array([0, 1, 0, 0, 0, 0], np.float32), (len(d), 1))  # closing along y
    appr = np.tile(np.array([1, 0, 0], np.float32), (len(d), 1))
    out = {"score": score, "sel": score.copy(), "dir": d6, "appr": appr}
    cands, sel, log = decode_frame(out, ps["xyz"], ps["pad"], DEC)
    rec = frame_record(cands, sel, log, {"frame": tmp_name})
    return pp.PageData(
        tmp_name,
        frame,
        {"xyz": ps["xyz"], "pad": ps["pad"], "pix": ps["pix"], "view": ps["view"], **out},
        None if rec is None else rec.to_dict(),
        {"task": "t", "cell": "M_tall_thin", "instance": "mug_0", "seed": 1, "method": "test"},
    )


def test_a_perfect_prediction_is_a_hit_with_small_errors():
    d = synthetic_page()
    e = d.errors()
    assert d.result_class() == "hit" and e["contact_cm"] < 3.0 and e["closing_deg"] < 5 and e["approach_deg"] < 5


def test_no_record_counts_as_wrong_target():
    d = synthetic_page()
    d.record = None
    assert d.result_class() == "wrong" and d.errors() is None


def test_round_page_and_thumbnails_are_written(tmp_path):
    d = synthetic_page()
    assert pg.round_page(d, ["first in index order"], tmp_path / "r.jpg").stat().st_size > 10_000
    d.record = None  # the page of a frame without a record still draws (every panel says what is missing)
    assert pg.round_page(d, ["first wrong"], tmp_path / "r2.jpg").exists()
    cam = d.cams[0]
    items = [
        {
            "rgb": d.frame["rgb"][0],
            "cam": cam,
            "truth": CONTACT,
            "point": CONTACT,
            "name": f"X_{i:03d}",
            "cls": c,
            "error_cm": 1.0 if c == "hit" else None,
        }
        for i, c in enumerate(("hit", "offset", "wrong", "hit"))
    ]
    assert pg.thumbs_page(items, "t", tmp_path / "t.jpg", cols=2).exists()


def row(name: str, cls: str) -> dict:
    return {"name": name, "cls": cls}


def test_selection_rule_is_by_index_and_class_only():
    main = {
        "C": [
            row("C_000", "hit"),
            row("C_001", "hit"),
            row("C_002", "wrong"),
            row("C_003", "offset"),
            row("C_004", "wrong"),
        ]
    }
    ref = {
        "C": [
            row("C_000", "hit"),
            row("C_001", "wrong"),
            row("C_002", "hit"),
            row("C_003", "offset"),
            row("C_004", "wrong"),
        ]
    }
    picks = {p["name"]: p["roles"] for p in pg.select_rounds(main, ref)}
    assert set(picks) == {"C_000", "C_001", "C_002", "C_003"}
    assert "first wrong" in picks["C_002"] and "main misses, S3-2 hits" in picks["C_002"]
    assert "first offset" in picks["C_003"] and "main hits, S3-2 misses" in picks["C_001"]
    assert pg.select_rounds(main, ref) == pg.select_rounds(main, ref)  # deterministic
