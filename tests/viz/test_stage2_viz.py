"""The stage-2 visualisation (AFFO-57): selection rules, the computations behind the figures, and a smoke run of the
figures on the committed data bundle (no NAS, no GPU)."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

from affordance_vla.viz.bundle import Bundle  # noqa: E402
from affordance_vla.viz.figures import frame_of, make, registry, supervision_frame  # noqa: E402
from affordance_vla.viz.framed import Q7_FRAME, S2_1_FRAME, FramedCameras  # noqa: E402
from affordance_vla.viz.injection import MOTION_SCALE_M, V_DEMO, V_REAL, chunk_path, snapshot_gamma  # noqa: E402
from affordance_vla.viz.selection import failure_type, select_samples, type_of  # noqa: E402
from affordance_vla.viz.supervision import CLASSES, cell_classes  # noqa: E402

BUNDLE = Path(__file__).resolve().parents[2] / "report/media/weekly_2026_12_07/affordance_stage2_viz/bundle"
needs_bundle = pytest.mark.skipif(not BUNDLE.is_dir(), reason="data bundle not in this checkout")


@pytest.fixture(scope="module")
def bundle() -> Bundle:
    return Bundle(BUNDLE)


def row(**kw) -> dict:
    return {"found": 0, "decoded": True, "named_top": 1, "contact_m": 0.05, "depth_along_ray_m": 0.0} | kw


def test_type_of_groups_all_objects():
    assert type_of("object:carrot") == "object"
    assert type_of("drawer_handle") == "drawer_handle"


@pytest.mark.parametrize(
    "kw, expected",
    [
        ({"found": 1}, "hit"),
        ({"decoded": False}, "target missed"),
        ({"named_top": 0}, "wrong target"),
        ({"contact_m": 0.05, "depth_along_ray_m": 0.045}, "depth wrong"),
        ({"contact_m": 0.05, "depth_along_ray_m": -0.01}, "position off"),
    ],
)
def test_failure_type_follows_the_evaluation_row(kw, expected):
    assert failure_type(row(**kw)) == expected


def test_a_hit_is_a_hit_even_if_another_instance_was_picked():
    assert failure_type(row(found=1, named_top=0)) == "hit"


def _pool() -> pd.DataFrame:
    recs = []
    for i, (kind, found) in enumerate(
        [
            ("drawer_handle", 0),
            ("drawer_handle", 1),
            ("knob", 0),
            ("object:x", 1),
            ("object:y", 0),
            ("object:z", 1),
            ("object:w", 0),
        ]
    ):
        recs.append(
            {
                "head": "dense",
                "seed": 0,
                "split": "unseen_both",
                "named": 1,
                "source": "demo",
                "views_on_target": 2,
                "kind": kind,
                "sample": f"s{i}",
                "task": "T",
                "decoded": True,
                "found": found,
                "named_top": 1,
                "contact_m": 0.01 if found else 0.06,
                "depth_along_ray_m": 0.0,
                "pixel_px": 3.0,
            }
        )
    return pd.DataFrame(recs)


def test_selection_takes_the_first_decoded_sample_of_each_type_by_name_not_by_result():
    cfg = {
        "seed": 0,
        "split": "unseen_both",
        "types": ["drawer_handle", "knob", "object"],
        "gallery": {"hits": 1, "fails": 1, "rng_seed": 0},
    }
    picks = select_samples(_pool(), cfg)
    typed = {p["type"]: p["sample"] for p in picks if any(r.startswith("type:") for r in p["roles"])}
    assert typed == {"drawer_handle": "s0", "knob": "s2", "object": "s3"}  # s0 is a miss: results do not matter
    assert select_samples(_pool(), cfg) == picks  # deterministic


def test_chunk_path_starts_at_the_gripper_and_scales_translation_only():
    chunk = np.zeros((16, 12))
    chunk[:, 0] = 1.0
    chunk[:, 3] = 5.0  # rotation dims are not part of the path
    path = chunk_path(np.array([0.1, 0.2, 0.3]), chunk)
    assert path.shape == (17, 3)
    assert np.allclose(path[0], [0.1, 0.2, 0.3])
    assert np.allclose(path[-1], [0.1 + 16 * MOTION_SCALE_M, 0.2, 0.3])


def test_snapshot_gamma_is_one_when_the_policy_realises_the_whole_change():
    rng = np.random.default_rng(0)
    pred = np.zeros((8, 16, 12))
    label = rng.normal(size=(2, 16, 12))
    mask = np.ones((2, 16, 12), bool)
    pred[V_REAL] = pred[V_DEMO] + label[0]
    gamma, cos = snapshot_gamma(pred, label, mask, 0, V_REAL)
    assert gamma == pytest.approx(1.0) and cos == pytest.approx(1.0)
    pred[V_REAL] = pred[V_DEMO] + 0.5 * label[0]
    assert snapshot_gamma(pred, label, mask, 0, V_REAL)[0] == pytest.approx(0.5)


@needs_bundle
def test_bundle_has_the_four_types_and_both_gallery_rows(bundle):
    assert [f.role["type"] for f in bundle.main_frames()] == ["drawer_handle", "door_handle", "knob", "object"]
    assert len(bundle.by_role("gallery:hit")) == 4 and len(bundle.by_role("gallery:fail")) == 4
    assert {f.role["failure"] for f in bundle.by_role("gallery:hit")} == {"hit"}
    assert all(f.role["failure"] != "hit" for f in bundle.by_role("gallery:fail"))


@needs_bundle
def test_bundle_is_small(bundle):
    size = sum(p.stat().st_size for p in BUNDLE.rglob("*") if p.is_file())
    assert size <= 20e6


@needs_bundle
def test_the_supervision_frame_shows_every_cell_class(bundle):
    c = cell_classes(supervision_frame(bundle))
    assert all((c == k).any() for k in range(len(CLASSES)))


@needs_bundle
def test_decoding_the_bundle_reproduces_the_stored_failure_of_a_main_sample(bundle):
    f = frame_of(bundle, "drawer_handle")
    cands, sel, _ = f.decode("dense", 0)
    assert len(cands) == len(sel) > 0
    err = min(np.linalg.norm(c.point - np.asarray(f.demo_grasp.point)) for c in cands)
    assert err < 0.10


@needs_bundle
@pytest.mark.parametrize("name", ["layers_knob", "supervision", "error_failures", "gallery", "routes", "edit_gain"])
def test_figures_render_from_the_bundle(bundle, name):
    import matplotlib.pyplot as plt

    fig = make(name, bundle)
    assert len(fig.axes) > 0
    plt.close(fig)


@needs_bundle
def test_registry_names_are_unique_and_cover_the_required_figures(bundle):
    names = list(registry(bundle))
    assert len(names) == len(set(names))
    for need in ("overview", "supervision", "error_cdf", "gallery", "curves", "routes", "edit_effect"):
        assert need in names
    assert sum(n.startswith("layers_") for n in names) == 4 and sum(n.startswith("scene_") for n in names) >= 2


def test_projection_refuses_points_of_another_frame():
    specs = {"cam": {"pos": [0.0, 0.0, 0.0], "rot": np.eye(3).tolist(), "focal": 200.0, "size": 224}}
    cams = FramedCameras.from_mujoco(Q7_FRAME, specs)
    uv, z = cams.project(0, np.array([[0.0, 0.0, -1.0]]), Q7_FRAME)  # a MuJoCo camera looks along -z
    assert np.allclose(uv, [[112.0, 112.0]]) and z[0] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="frame"):
        cams.project(0, np.array([[0.0, 0.0, -1.0]]), S2_1_FRAME)


@needs_bundle
def test_q7_points_and_cameras_are_in_the_same_labelled_frame(bundle):
    q7 = bundle.q7()
    assert q7["meta"]["frame"] == bundle.q7_cameras().frame == Q7_FRAME
    with pytest.raises(ValueError, match="frame"):  # the S2-1 cameras are posed in another frame (0.7 m apart in z)
        frame_of(bundle, "drawer_handle").framed_cameras.project(0, q7["arrays"]["gripper"][:1], Q7_FRAME)


@needs_bundle
def test_in_every_q7_snapshot_the_gripper_is_inside_the_image_in_at_least_one_view(bundle):
    q7, cams = bundle.q7(), bundle.q7_cameras()
    size = q7["arrays"]["images"].shape[2]
    for k, g in enumerate(q7["arrays"]["gripper"]):
        inside = []
        for v in range(2):
            uv, z = cams.project(v, g[None], Q7_FRAME)
            inside.append(bool(z[0] > 0 and (uv[0] >= 0).all() and (uv[0] < size).all()))
        assert any(inside), f"snapshot {k}: the gripper is outside both views"
