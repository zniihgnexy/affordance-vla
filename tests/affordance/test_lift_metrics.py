"""3D lifting, view agreement, and the metrics, on made-up data with known answers (S1-1)."""

import numpy as np
import pytest

from affordance_vla.affordance import metrics as m
from affordance_vla.affordance.lift import lift_depth, project, to_point_map, view_agreement
from tests.affordance.synth import HANDLE, scene, two_cameras, wall_depth


def test_lift_then_project_returns_the_pixel():
    cam = two_cameras()[0]
    depth = wall_depth(cam)
    pts = lift_depth(cam, depth)
    assert np.allclose(pts[..., 0], 1.0, atol=1e-5)  # every point is on the wall x = 1
    uv, z = project(cam, pts[100, 50])
    assert np.allclose(uv[0], [50.5, 100.5], atol=1e-3) and z[0] == pytest.approx(depth[100, 50], abs=1e-5)


def test_two_views_of_one_wall_agree_in_3d():
    views = scene([HANDLE])
    pm = to_point_map(views)
    masks = [v.inst == 1 for v in views]
    agree = view_agreement(pm, masks)
    assert agree["median_m"] < 0.01 and agree["overlap"] > 0.9
    shifted = to_point_map(views)
    shifted.points[1] = shifted.points[1] + np.array([0.05, 0, 0])
    assert view_agreement(shifted, masks)["median_m"] > 0.04


def test_contact_error_pixel_error_and_hits():
    assert m.contact_error_m([0, 0, 0], [0.03, 0.04, 0]) == pytest.approx(0.05)
    cam = two_cameras()[0]
    assert m.pixel_error(cam, [1, 0.0, 0.9], [1, 0.0, 0.9]) == 0.0
    assert m.pixel_error(cam, [1, 0.0, 0.9], [1, 0.05, 0.9]) > 5
    hits = m.contact_hits([0.005, 0.015, 0.025, 0.2, np.nan])
    assert hits == {"hit@1cm": 0.2, "hit@2cm": 0.4, "hit@3cm": 0.6}


def test_angle_metrics_know_what_is_undirected():
    assert m.closing_error_deg([1, 0, 0], [-1, 0, 0]) == pytest.approx(0.0)
    assert m.approach_error_deg([1, 0, 0], [-1, 0, 0]) == pytest.approx(180.0)
    assert m.axis_signed_error_deg([0, 0, 1], [0, 0, -1]) == pytest.approx(180.0)
    assert m.axis_offset_m([0, 0.1, 5], [0, 0, 1], [0, 0, 0]) == pytest.approx(0.1)


def test_matching_is_one_to_one_and_recall_counts_only_distinct_truths():
    pred = np.array([[0, 0, 0], [0.5, 0, 0]])
    true = np.array([[0.01, 0, 0], [0.02, 0, 0]])
    assert m.match(pred, true, 0.03) == [(0, 0)]  # the second truth has no prediction of its own
    # truths 0 and 1 are 1 cm apart and have the same closing line: one distinct grasp; truth 2 is far: another
    true3 = np.array([[0, 0, 0], [0.01, 0, 0], [0.2, 0, 0]])
    closing = np.array([[0, 1, 0]] * 3, float)
    assert m.distinct_truths(true3, closing) == [0, 2]
    assert m.multi_candidate_recall([[0, 0, 0]], true3, closing) == pytest.approx(0.5)
    assert m.multi_candidate_recall([[0, 0, 0], [0.2, 0, 0.01]], true3, closing) == pytest.approx(1.0)
    # two truths at the same place whose closing lines differ by 90 degrees are two different grasps
    assert m.distinct_truths(np.zeros((2, 3)), np.array([[1, 0, 0], [0, 1, 0.0]])) == [0, 1]


def test_target_selection():
    assert m.target_selected(3, 3) and not m.target_selected(2, 3) and not m.target_selected(None, 3)


def test_depth_errors_skip_ignored_cells():
    a, b = scene([HANDLE])[0], scene([HANDLE])[0]
    b.depth = b.depth + 0.02
    a.inst[:10] = -1  # ignored in the truth: not counted
    out = m.depth_errors(b, a)
    assert (
        out["depth_median_m"] == pytest.approx(0.02, abs=1e-5)
        and out["n"] == (a.depth > 0).sum() - (a.depth[:10] > 0).sum()
    )
    assert out["point_median_m"] > 0.02  # a depth error moves the point along the ray, which is longer than z


def test_calibration_separates_a_good_confidence_from_a_flat_one():
    rng = np.random.default_rng(0)
    conf = rng.random(2000)
    correct = rng.random(2000) < conf  # calibrated by construction
    good = m.calibration(conf, correct)
    assert good["ece"] < 0.06 and good["rank_corr"] > 0.3
    flat = m.calibration(np.full(2000, 0.9), correct)
    assert flat["ece"] > 0.3 and np.isnan(flat["rank_corr"])
    assert m.calibration([0.5], [1])["ece"] is None
