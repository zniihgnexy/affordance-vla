"""The R2 review pack's summary helpers and bundle reader (AFFO-66): pure functions, no simulator, no GPU."""

import json

import numpy as np
import pytest

from affordance_vla.viz.r2_data import Bundle, SparseFrames
from affordance_vla.viz.r2_summary import pass_lines_text, verdict, wilson


def test_wilson_interval_contains_the_rate_and_stays_inside_zero_one():
    lo, hi = wilson(9, 18)
    assert lo < 0.5 < hi
    assert 0.0 <= lo and hi <= 1.0
    assert wilson(0, 0) == (0.0, 0.0)


def test_verdict_says_not_evaluated_when_a_group_is_missing():
    assert verdict({"difference": None, "retained": None}, False) == "not evaluated (a group is missing)"
    assert verdict({"difference": 0.12}, True) == "True"


def test_pass_lines_text_lists_the_three_lines_without_a_conclusion():
    empty = {"difference": None, "ci95": None, "passes": False}
    summary = {
        "pass_lines": {
            "line1_k_gt_minus_c0": empty,
            "line2_k_gt_minus_i_gt": empty,
            "line3_retained_main": {"retained": None, "ci95": None, "passes": False},
            "line1_gap_k_gt": {"gap": None},
            "line1_gap_c0": {"gap": 0.267},
            "line1_gap_difference": {"gap_difference": None, "ci95": None},
        }
    }
    text = pass_lines_text(summary)
    assert text.count("not evaluated") == 3 and "undefined" in text and "no main conclusion" in text


def test_sparse_frames_reports_a_frame_the_bundle_did_not_keep(tmp_path):
    np.savez_compressed(tmp_path / "f.npz", f3=np.zeros(4, np.uint8))
    frames = SparseFrames(tmp_path / "f.npz")
    with pytest.raises(KeyError, match="was not kept"):
        frames[7]


def test_bundle_lists_the_groups_that_ran_in_a_cell(tmp_path):
    rows = [{"group": "C0", "cell": "M_seen", "index": 0}, {"group": "K-GT", "cell": "M_seen", "index": 0}]
    (tmp_path / "rows.json").write_text(json.dumps(rows))
    (tmp_path / "selection.json").write_text("{}")
    bundle = Bundle(tmp_path)
    assert bundle.groups_of("M_seen") == ["C0", "K-GT"] and bundle.groups_of("D_seen") == []
    assert bundle.row("C0", "M_seen", 0) is not None and bundle.episode("C0", "M_seen", 0) is None
