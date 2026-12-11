"""AFFO-71: the S5 benchmark's scoring and manifest (no simulator)."""

import json

import numpy as np
import pytest

from affordance_vla.affordance import s5_bench as bench
from affordance_vla.affordance import s5_score as sc
from affordance_vla.affordance.record import Grasp, Part, Record


def rec(point, closing=(1, 0, 0), approach=(0, 0, -1)) -> dict:
    g = Grasp("g0", "test", list(point), list(approach), list(closing), 0.0, 0.0)
    return Record(Part("obj", "object:mug", "base"), [g], None, selected="g0", frame="base").to_dict()


TRUTH = {"truth_record": rec((0.2, 0.0, 0.9))}


def test_classes_follow_the_three_distance_bands():
    assert sc.classify(0.03) == "hit" and sc.classify(0.031) == "offset"
    assert sc.classify(0.10) == "offset" and sc.classify(0.101) == "wrong"
    assert sc.classify(float("nan")) == "wrong"


def test_score_frame_gives_errors_in_cm_and_degrees():
    row = sc.score_frame({"record": rec((0.2, 0.04, 0.9), (0, 1, 0), (1, 0, 0))}, TRUTH)
    assert row["error_cm"] == pytest.approx(4.0) and row["cls"] == "offset"
    assert row["closing_deg"] == pytest.approx(90.0) and row["approach_deg"] == pytest.approx(90.0)


def test_a_missing_record_counts_as_wrong_target_with_its_reason():
    row = sc.score_frame({"record": None, "status": "handle_not_visible"}, TRUTH)
    assert row["cls"] == "wrong" and row["status"] == "handle_not_visible" and np.isnan(row["error_cm"])
    assert sc.score_frame({"record": None}, TRUTH)["status"] == "no_record"


def test_summary_counts_and_medians_skip_missing_records():
    rows = [
        {**sc.score_frame({"record": rec((0.2, 0.01 * k, 0.9))}, TRUTH), "name": f"f{k}"} for k in (1, 2, 5, 20)
    ] + [{**sc.score_frame({"record": None}, TRUTH), "name": "f9"}]
    s = sc.summarize(rows)
    assert s["counts"] == {"hit": 2, "offset": 1, "wrong": 2} and s["n_no_record"] == 1
    assert s["error_cm_median"] == pytest.approx(3.5) and s["hit3_rate"] == pytest.approx(0.4)


def test_paired_difference_is_reproducible_and_needs_the_same_frames():
    a = [{"name": str(i), "hit": float(i % 2), "wrong": 0.0, "error_cm": 1.0} for i in range(20)]
    b = [{"name": str(i), "hit": 0.0, "wrong": 1.0, "error_cm": 3.0} for i in range(20)]
    p, q = sc.paired(a, b), sc.paired(a, b)
    assert p == q and p["hit"]["diff"] == pytest.approx(0.5) and p["wrong"]["diff"] == pytest.approx(-1.0)
    assert p["wrong"]["lo"] == p["wrong"]["hi"] == -1.0 and p["error_cm"]["diff"] == pytest.approx(-2.0)
    with pytest.raises(ValueError):
        sc.paired(a, b[::-1])


def test_pass_line_needs_both_conditions():
    s = {"hit3_rate": 0.55, "wrong_rate": 0.12}
    out = sc.pass_line(s, {"hit3_min": 0.5, "wrong_max": 0.1})
    assert out["hit3_ok"] and not out["wrong_ok"] and not out["passed"]


def test_manifest_hashes_detect_a_changed_frame(tmp_path):
    (tmp_path / "frames").mkdir()
    frame = {
        **{
            k: np.zeros(3)
            for k in (
                "rgb",
                "depth",
                "K",
                "T",
                "geom",
                "target_mask",
                "gt_contact_base",
                "gt_contact_world",
                "s21_R",
                "s21_t",
            )
        },
        "truth_record": json.dumps(TRUTH["truth_record"]),
        "describe": json.dumps({"variant": "M_seen"}),
        "target_name": "obj",
        "lang": "pick",
        "frame_sha": "x",
        "cell": "M_seen",
        "task": "T",
        "seed": 1,
        "index": 0,
    }
    np.savez(tmp_path / "frames" / "M_seen_000.npz", **frame)
    manifest = bench.build_manifest(tmp_path, "abc", ["M_seen"], 1)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert manifest["n_frames"] == 1 and bench.verify_manifest(tmp_path) == []
    (tmp_path / "truth" / "M_seen_000.json").write_text("{}")
    assert bench.verify_manifest(tmp_path) == ["truth/M_seen_000.json"]
    with pytest.raises(FileNotFoundError):
        bench.build_manifest(tmp_path, "abc", ["M_seen"], 2)


def test_inputs_loader_returns_no_truth(tmp_path):
    frame = {
        k: np.zeros(3) for k in ("rgb", "depth", "K", "T", "geom", "target_mask", "gt_contact_base", "s21_R", "s21_t")
    }
    np.savez(
        tmp_path / "f.npz",
        **frame,
        lang="x",
        frame_sha="y",
        cell="c",
        index=0,
        seed=1,
        truth_record="{}",
        target_name="obj",
    )
    got = bench.load_inputs(tmp_path / "f.npz")
    assert not set(got) & set(bench.NOT_INPUTS)


def test_registered_files_parse_and_hold_the_pass_line():
    from pathlib import Path

    from affordance_vla.config import load_config

    root = Path(__file__).resolve().parents[2]
    reg = load_config(root / "configs/affordance/s5_score.yaml")
    assert reg["pass_line"] == {"cell": "M_tall_thin", "hit3_min": 0.5, "wrong_max": 0.1}
    assert reg["paired"]["bootstrap"]["draws"] == sc.BOOT and reg["paired"]["bootstrap"]["seed"] == sc.BOOT_SEED
    assert reg["classes_cm"] == {"hit_max": sc.HIT_M * 100, "wrong_min": sc.WRONG_M * 100}
    assert load_config(root / "configs/affordance/s5_bench.yaml")["cells"] == ["M_seen", "M_tall_thin", "D_seen"]
