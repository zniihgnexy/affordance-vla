"""Retrieval and prediction checks of the interaction descriptor on small synthetic tables (AFFO-32)."""

import numpy as np
import pytest

from affordance_vla.analysis import interaction_checks as chk
from affordance_vla.analysis import interaction_predict as pred
from affordance_vla.analysis import interaction_run as run
from affordance_vla.plan import rc365_interaction_features as feat


def _table(n_per: int = 12, noise: float = 0.05, seed: int = 0) -> chk.Table:
    """Two action types in two blobs; events come from `n_per` kitchens, one event per type each."""
    rng = np.random.default_rng(seed)
    action = np.array(["a", "b"] * n_per)
    kitchen = np.repeat([f"k{i}" for i in range(n_per)], 2)
    centre = np.where(action == "a", 1.0, -1.0)[:, None] * np.ones((1, 4))
    x = centre + noise * rng.standard_normal((2 * n_per, 4))
    closing = np.tile([1.0, 0.0, 0.0], (2 * n_per, 1))
    return chk.Table(
        {"f": x, "junk": rng.standard_normal((2 * n_per, 3))},
        action,
        kitchen,
        np.array([""] * (2 * n_per)),
        np.array(["pretrain"] * (2 * n_per)),
        closing,
        np.full((2 * n_per, 3), np.nan),
    )


def test_line_angle_ignores_the_sign_and_vector_angle_does_not():
    a, b = np.array([[1.0, 0, 0]]), np.array([[-1.0, 0, 0]])
    assert chk.line_angle_deg(a, b)[0] == pytest.approx(0.0)
    assert chk.vector_angle_deg(a, b)[0] == pytest.approx(180.0)


def test_standardising_uses_the_gallery_only_and_weighs_blocks_equally():
    gallery = {"a": np.array([[0.0], [2.0]]), "b": np.array([[0.0, 0.0], [4.0, 4.0]])}
    query = {"a": np.array([[1.0]]), "b": np.array([[2.0, 2.0]])}
    g, q = chk.assemble(["a", "b"], gallery, query)
    assert g.shape == (2, 3) and q.shape == (1, 3)
    assert q[0] == pytest.approx([0.0, 0.0, 0.0])  # the query sits at the gallery mean
    assert np.abs(g[:, 0]) == pytest.approx([1.0, 1.0])  # one column, unit standard deviation, weight 1
    assert np.abs(g[:, 1:]) == pytest.approx(np.full((2, 2), 1 / np.sqrt(2)))  # two columns share the weight of one


def test_leave_one_kitchen_out_retrieval_finds_the_type_of_separable_blobs():
    table = _table()
    result = chk.leave_group_out(table, ["f"])
    assert result["accuracy"] == 1.0 and result["balanced_accuracy"] == 1.0
    assert result["n"] == len(table)


def test_uninformative_features_retrieve_at_chance():
    result = chk.leave_group_out(_table(n_per=40), ["junk"])
    assert 0.3 < result["accuracy"] < 0.7


def test_class_ratio_is_small_for_separable_types_and_about_one_for_noise():
    assert chk.class_ratio(_table(), ["f"])["ratio"] < 0.3
    assert chk.class_ratio(_table(n_per=40), ["junk"])["ratio"] == pytest.approx(1.0, abs=0.1)


def test_transfer_retrieval_reports_the_angle_error_of_the_neighbours_label():
    gallery, query = _table(seed=1), _table(seed=2)
    query = chk.Table(
        query.blocks,
        query.action,
        query.kitchen,
        query.instance,
        query.split,
        np.tile([0.0, 1.0, 0.0], (len(query), 1)),
        query.motion,
    )
    out = chk.retrieval(gallery, query, ["f"])
    assert out["accuracy"] == 1.0
    assert out["closing"]["median_deg"] == pytest.approx(90.0)
    assert out["motion"]["n"] == 0 and out["motion"]["median_deg"] is None


def test_ridge_recovers_a_linear_map_in_both_the_feature_and_the_sample_space():
    rng = np.random.default_rng(0)
    w = rng.standard_normal((5, 2))
    x = rng.standard_normal((200, 5))  # more samples than features: the primal system
    y = x @ w + 0.3
    assert np.abs(pred.ridge_predict(pred.ridge_fit(x, y, 1e-6), x) - y).max() < 1e-3
    x = rng.standard_normal((20, 60))  # more features than samples: the dual system, which fits the training rows
    y = x[:, :5] @ w + 0.3
    assert np.abs(pred.ridge_predict(pred.ridge_fit(x, y, 1e-6), x) - y).max() < 1e-3


def test_knn_vectors_average_the_neighbours_and_normalise():
    gx = np.array([[0.0], [0.1], [10.0]])
    gy = np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])
    out = pred.knn_vectors(gx, gy, np.array([[0.05]]), k=2)
    assert out[0] == pytest.approx([2**-0.5, 2**-0.5, 0.0])


def test_check_predict_beats_the_references_when_the_feature_tells_the_label():
    rng = np.random.default_rng(0)
    n = 60
    x = rng.standard_normal((n, 3))
    motion = np.stack([x[:, 0], x[:, 1], np.full(n, 3.0)], axis=1)
    motion /= np.linalg.norm(motion, axis=1, keepdims=True)
    action = np.where(x[:, 0] > 0, "a", "b")
    tables = []
    for lo, hi in ((0, 40), (40, 60)):
        tables.append(
            chk.Table(
                {"f": x[lo:hi]},
                action[lo:hi],
                np.array([f"k{i}" for i in range(lo, hi)]),
                np.array([""] * (hi - lo)),
                np.array(["s"] * (hi - lo)),
                np.tile([1.0, 0, 0], (hi - lo, 1)),
                motion[lo:hi],
            )
        )
    targets = {
        "closing_train": tables[0].closing,
        "closing_test": tables[1].closing,
        "motion_train": motion[:40],
        "motion_test": motion[40:],
    }
    out = run.check_predict(tables[0], tables[1], {"f": ["f"]}, targets, ["knn", "ridge"])
    ref = out["reference"]["motion_mean_direction"]["median_deg"]
    assert out["sets"]["f"]["ridge"]["motion"]["median_deg"] < ref
    assert out["sets"]["f"]["ridge"]["type_accuracy"] > 0.8
    assert out["reference"]["closing_unchanged"]["median_deg"] == pytest.approx(0.0)


def test_wilson_interval_contains_the_proportion_and_is_nan_for_no_events():
    lo, hi = run.wilson(8, 10)
    assert lo < 0.8 < hi and 0 <= lo and hi <= 1
    assert np.isnan(run.wilson(0, 0)[0])


def test_motion_features_and_targets_from_a_synthetic_track():
    steps = np.arange(-20, 21) + 100
    centre = np.stack([np.zeros(41), np.zeros(41), np.linspace(0, 0.4, 41)], axis=1)  # rises 1 cm per step
    event = {
        "track_step": steps,
        "track_centre": centre,
        "track_rot": np.tile(np.eye(3), (41, 1, 1)),
        "track_axis": np.tile([0.0, 0, 1], (41, 1)),
        "track_q": np.linspace(0, 1, 41),
    }
    meta = {"step": 100, "joint_range": [0.0, 2.0]}
    out = feat.motion_features(event, meta, 2, True)
    assert out[0:3] == pytest.approx([0, 0, 0.1 / 0.1], abs=1e-6)  # 10 steps back: 10 cm / MOTION_SCALE_M
    assert out[3:6] == pytest.approx([0, 0, 0.2 / 0.1], abs=1e-6)
    assert out[6:12] == pytest.approx([0, 0, 0, 0, 0, 1.0])  # outer product of z with z, upper triangle
    assert out[12] == pytest.approx(0.5 / 2.0) and out[13] == 1.0
    assert feat.motion_features(event, meta, 2, False)[3:6] == pytest.approx([0, 0, 0])
    assert feat.motion_features(event, meta, 4, True)[3:6] == pytest.approx([0, 0, 0])  # no step t0 + 40
