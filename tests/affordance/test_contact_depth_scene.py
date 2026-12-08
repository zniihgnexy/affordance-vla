"""The contact-depth layer, several labelled instances in one frame, and their per-target evaluation (S1-1, v3)."""

import numpy as np

from affordance_vla.affordance import geometry as geo
from affordance_vla.affordance import io as aio
from affordance_vla.affordance import record as rec
from affordance_vla.affordance import tables as tb
from affordance_vla.affordance.decode import DecodeConfig, decode_maps
from affordance_vla.affordance.evaluate import ALL_VARIANTS
from affordance_vla.affordance.evaluate_scene import evaluate_scene
from affordance_vla.affordance.labels import patchify
from affordance_vla.affordance.schema import sym6_top_line
from tests.affordance.synth import HANDLE, scene

BEHIND = dict(HANDLE, point=[1.05, 0.05, 0.9])  # the true contact is 5 cm behind the surface the cameras see
OTHER = dict(HANDLE, inst=2, kind="knob", point=[1.0, -0.25, 0.7], closing=[0, 0, 1], half_y=0.05, half_z=0.05)


def truth(spec, source="demo", named=True):
    g = rec.Grasp("g", spec["kind"], spec["point"], spec["approach"], spec["closing"], 0.09, 0.05)
    r = rec.Record(rec.Part("p", spec["kind"], "base", "oracle", 1.0, ""), [g], None, frame="base")
    return {"record": r, "kind": spec["kind"], "source": source, "named": named, "inst": spec["inst"],
            "contact_on_target": [True, True]}  # fmt: skip


def test_the_surface_depth_misses_a_contact_behind_the_surface_and_the_layer_finds_it():
    one_view = scene([BEHIND], with_cdepth=True)[:1]
    plain = decode_maps(one_view)[0]
    layered = decode_maps(one_view, DecodeConfig(use_contact_depth=True))[0]
    p = np.array(BEHIND["point"])
    assert np.linalg.norm(plain.point - p) > 0.04
    assert np.linalg.norm(layered.point - p) < 0.006
    assert layered.rules["point"].startswith("peak ray at the contact-depth layer")


def test_two_views_with_the_layer_average_the_contact_points():
    c = decode_maps(scene([BEHIND], with_cdepth=True), DecodeConfig(use_contact_depth=True))[0]
    assert np.linalg.norm(c.point - np.array(BEHIND["point"])) < 0.006 and len(c.peaks) == 2


def test_the_layer_survives_patchify_and_files(tmp_path):
    view = scene([BEHIND], with_cdepth=True)[0]
    cells = patchify(view, 16, with_offset=True)
    assert cells.cdepth.shape == (16, 16) and abs(cells.cdepth.max() - view.cdepth.max()) < 0.02
    aio.save_view(view, tmp_path / "v.npz")
    back = aio.load_view(tmp_path / "v.npz")
    assert np.array_equal(back.cdepth, view.cdepth) and back.cdepth.dtype == np.float32


def test_without_the_flag_nothing_changes():
    with_layer = decode_maps(scene([HANDLE], with_cdepth=True))[0]
    without = decode_maps(scene([HANDLE]))[0]
    assert np.allclose(with_layer.point, without.point) and np.allclose(with_layer.closing, without.closing)


def test_each_target_keeps_its_own_direction_and_unseen_targets_are_skipped():
    view = scene([HANDLE, OTHER], with_3d=True)[0]
    line1 = sym6_top_line(view.dir3d[:, view.inst == 1].mean(1))
    line2 = sym6_top_line(view.dir3d[:, view.inst == 2].mean(1))
    assert geo.line_angle_deg(line1, np.array(HANDLE["closing"])) < 0.5
    assert geo.line_angle_deg(line2, np.array(OTHER["closing"])) < 0.5
    hidden = dict(OTHER, half_y=0.0)  # its point is in view but it has no pixel there (occluded)
    heat = scene([HANDLE, hidden])[0].score[130:175, 150:185].max()
    skipped = scene([HANDLE, hidden], require_pixels=True)[0]
    assert heat > 0.5 > skipped.score[130:175, 150:185].max() and skipped.score.max() > 0.9


def test_scene_evaluation_matches_each_target_and_counts_the_missed_one():
    views = scene([HANDLE, OTHER], with_cdepth=True)
    targets = [truth(HANDLE), truth(OTHER, "template", False)]
    frame, rows = evaluate_scene(views, targets, {}, ALL_VARIANTS["pixel_cd"])
    assert frame["n_targets"] == 2 and frame["n_candidates"] == 2 and frame["recall"] == 1.0
    assert frame["named_found"] == 1 and frame["precision"] == 1.0 and frame["chance_top"] == 0.5
    assert [r["source"] for r in rows] == ["demo", "template"] and all(r["top_contact_m"] < 0.01 for r in rows)
    ghost = dict(OTHER, inst=3, kind="knob", point=[1.0, 0.3, 0.6])  # a true target nobody painted
    frame2, rows2 = evaluate_scene(views, targets + [truth(ghost, "template", False)], {}, ALL_VARIANTS["pixel_cd"])
    assert frame2["recall"] == 2 / 3 and rows2[2]["decoded"] is False
    out = tb.summarise_frames([frame, frame2])
    assert out["n"] == 2 and out["named_found mean"] == 1.0 and abs(out["recall mean"] - (1 + 2 / 3) / 2) < 1e-9
    assert tb.summarise(rows2)["hit@2cm"] == 2 / 3
