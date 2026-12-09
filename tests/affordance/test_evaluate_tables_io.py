"""Per-sample evaluation, tables, overlay and view I/O on the synthetic scene (S1-1)."""

import numpy as np

from affordance_vla.affordance import io as aio
from affordance_vla.affordance import record as rec
from affordance_vla.affordance import tables as tb
from affordance_vla.affordance.decode import decode_maps
from affordance_vla.affordance.evaluate import VARIANTS, evaluate_sample
from affordance_vla.affordance.labels import patchify
from affordance_vla.affordance.overlay import draw_view
from affordance_vla.affordance.record import unit
from affordance_vla.affordance.templates import fit_templates
from tests.affordance.synth import HANDLE, scene


def truth_record(spec=HANDLE):
    g = rec.Grasp("g0", "demo", spec["point"], spec["approach"], spec["closing"], 0.09, 0.05)
    m = rec.Motion("slide", "j", [1, 0, 0], spec["point"], -1.0, 0.0, 0.3, [-0.6, 0.0])
    return rec.Record(rec.Part("h", spec["kind"], "door", "oracle", 1.0, "H1"), [g], m, selected="g0", frame="base")


def test_evaluate_sample_reports_each_field_and_the_template_errors():
    truth = truth_record()
    tpl = fit_templates([truth])
    row = evaluate_sample(scene([HANDLE], with_3d=True), truth, tpl, VARIANTS["pixel_3d"])
    assert row["decoded"] and row["top_is_target"] and row["top_hit"] == 1 and row["recall"] == 1.0
    assert row["top_contact_m"] < 0.005 and row["top_closing_deg"] < 0.5 and row["top_approach_deg"] < 0.5
    assert row["width_err_m"] == 0.0 and row["travel_err"] < 1e-9
    assert row["axis_signed_deg"] < 1.0 and row["joint_type_ok"] == 1
    assert row["view_agree_median_m"] < 0.01


def test_every_variant_runs_and_the_3d_variants_do_not_lose_the_line():
    truth = truth_record()
    views = scene([HANDLE], with_3d=True)
    rows = {name: evaluate_sample(views, truth, {}, v) for name, v in VARIANTS.items()}
    assert all(r["decoded"] for r in rows.values())
    assert rows["pixel_3d"]["top_closing_deg"] < 0.5 and rows["patch16_offset_3d"]["top_closing_deg"] < 0.5


def test_a_map_with_no_peak_is_counted_as_a_miss_in_the_hit_rates():
    truth = truth_record()
    views = scene([HANDLE])
    for v in views:
        v.score[:] = 0
    miss = evaluate_sample(views, truth, {}, VARIANTS["pixel"])
    hit = evaluate_sample(scene([HANDLE]), truth, {}, VARIANTS["pixel"])
    out = tb.summarise([miss, hit])
    assert miss == {"n_candidates": 0, "kind": "drawer_handle", "decoded": False}
    assert out["n"] == 2 and out["decoded"] == 0.5 and out["hit@2cm"] == 0.5 and out["hit@1cm"] == 0.5


def test_tables_group_and_write_markdown():
    rows = [
        {"category": "a", "decoded": True, "top_contact_m": 0.01, "top_closing_deg": 2.0},
        {"category": "a", "decoded": True, "top_contact_m": 0.03, "top_closing_deg": 4.0},
        {"category": "b", "decoded": True, "top_contact_m": 0.005, "top_closing_deg": 1.0},
    ]
    groups = tb.group_by(rows, ("category",))
    assert list(groups) == [("a",), ("b",)]
    s = tb.summarise(groups[("a",)])
    assert s["contact cm med"] == 2.0 and s["closing deg med"] == 3.0 and s["hit@3cm"] == 1.0 and s["hit@1cm"] == 0.5
    md = tb.markdown([{"x": 1.2345, "y": None}], ["x", "y"])
    assert "1.23" in md and "| - |" in md


def test_view_files_round_trip_and_patchify_keeps_the_ids(tmp_path):
    view = scene([HANDLE], with_3d=True)[0]
    aio.save_view(view, tmp_path / "v.npz")
    back = aio.load_view(tmp_path / "v.npz")
    assert back.camera.name == view.camera.name and np.allclose(back.camera.K, view.camera.K)
    assert np.array_equal(back.inst, view.inst) and np.allclose(back.depth, view.depth)
    assert (
        np.abs(back.score - view.score).max() < 1e-3
        and back.dir3d.shape == (6, 256, 256)
        and back.kinds == {1: "drawer_handle"}
    )
    cells = patchify(view, 16, with_offset=True)
    assert cells.shape == (16, 16) and cells.patch == 16 and cells.offset.shape == (2, 16, 16)
    assert set(np.unique(cells.inst)) == {0, 1} and cells.score.max() == view.score.max()
    aio.save_view(cells, tmp_path / "c.npz")
    assert aio.load_view(tmp_path / "c.npz").patch == 16


def test_overlay_draws_candidates_and_truth_on_a_copy():
    view = scene([HANDLE])[0]
    rgb = np.full((256, 256, 3), 128, np.uint8)
    cands = decode_maps(scene([HANDLE]))
    t = [{"point": HANDLE["point"], "closing": unit(HANDLE["closing"]), "approach": HANDLE["approach"]}]
    out = draw_view(rgb, view, view.camera, cands, t, "title")
    assert out.shape == (276, 256, 3) and (out[20:] != 128).any() and (rgb == 128).all()
