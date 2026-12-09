"""AFFO-63: the category-level interaction field and the labels read from it (synthetic mugs, no simulator)."""

import numpy as np
import pytest

from affordance_vla.affordance import category as cat
from affordance_vla.affordance import record as rec
from affordance_vla.affordance.category_map import CategoryGrasp, CategorySource, carry
from affordance_vla.plan import handle_align as align
from affordance_vla.plan import rc365_symmetry as sym
from affordance_vla.plan.category_frame import fit_frame
from affordance_vla.plan.category_transfer import Source, category_map, transfer_nearest
from affordance_vla.plan.interaction_labels import Grasp
from affordance_vla.sim.object_surface import Surface

UP = np.array([0.0, 0.0, 1.0])


def mug(radius=0.04, height=0.09, reach=0.03, seed=0) -> Surface:
    """A cylinder shell with a handle bar sticking out along +x (body frame, z up)."""
    rng = np.random.default_rng(seed)
    a = rng.uniform(0, 2 * np.pi, 1500)
    body = np.stack([radius * np.cos(a), radius * np.sin(a), rng.uniform(0, height, 1500)], 1)
    n_body = np.stack([np.cos(a), np.sin(a), np.zeros_like(a)], 1)
    t = np.linspace(0, 1, 120)
    bar = np.stack([radius + reach * t, 0.004 * rng.standard_normal(120), height * (0.25 + 0.5 * rng.random(120))], 1)
    n_bar = np.tile([0.0, 1.0, 0.0], (120, 1))
    return Surface(np.concatenate([body, bar]), np.concatenate([n_body, n_bar]))


def handle_grasp(radius=0.04, height=0.09, reach=0.03, dz=0.0) -> CategoryGrasp:
    centre = np.array([radius + 0.5 * reach, 0.0, height * 0.5 + dz])
    return CategoryGrasp(centre, np.array([0.0, 1.0, 0.0]), np.array([-1.0, 0.0, 0.0]), np.array([-0.6, 0.0, -0.8]))


def source(name, scale=1.0, reach=0.03, n=4) -> CategorySource:
    s = mug(0.04 * scale, 0.09 * scale, reach * scale, seed=hash(name) % 100)
    grasps = tuple(handle_grasp(0.04 * scale, 0.09 * scale, reach * scale, dz=0.004 * k) for k in range(n))
    return CategorySource(name, s, fit_frame(s.points, UP), grasps, ())


@pytest.fixture(scope="module")
def sources():
    return [source("a", 1.0), source("b", 1.1, 0.032), source("c", 0.9, 0.028)]


def to_geom(surface, name="m", yaw=0.0):
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return cat.InstanceGeometry(name, surface, rot, np.array([1.0, 2.0, 0.9]), np.eye(3), np.array([0.0, 0.0, 0.0]), UP)


def test_field_equals_the_plain_category_map_of_aligned_sources_without_ring(sources):
    """On handle-only grasps the field is AFFO-15's `category_map` (weights and closing tensors)."""
    from affordance_vla.affordance.category_map import build_field

    old = category_map(
        [
            Source(s.name, s.frame, s.surface, [Grasp(g.centre, g.closing, g.approach) for g in s.grasps])
            for s in sources
        ]
    )
    new = build_field(sources)
    assert np.allclose(old.total, new.total) and np.allclose(old.tensor, new.tensor)


def test_carry_equals_transfer_nearest_for_score_and_axis(sources):
    from affordance_vla.affordance.category_map import build_field

    field = build_field(sources)
    old_map = category_map(
        [
            Source(s.name, s.frame, s.surface, [Grasp(g.centre, g.closing, g.approach) for g in s.grasps])
            for s in sources
        ]
    )
    surf = mug(0.036, 0.1, 0.03, seed=5)
    frame = fit_frame(surf.points, UP)
    old = transfer_nearest(old_map, frame, surf, "t")
    new = carry(field, frame, surf)
    assert np.allclose(old.score, new.score)
    touched = np.linalg.norm(old.axis, axis=1) > 0
    assert np.allclose(np.abs((old.axis * new.axis).sum(1))[touched], 1.0, atol=1e-6)


def test_ring_fill_matches_ring_treatment(sources):
    """A body grasp is repeated around the vertical axis exactly as `RingTreatment` does (same copies, same order)."""
    body = CategoryGrasp(
        np.array([0.0, -0.04, 0.045]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.zeros(3)
    )
    src = [CategorySource(s.name, s.surface, s.frame, s.grasps + (body,), ()) for s in sources]
    from affordance_vla.affordance.category_map import ring_filled

    mine = ring_filled(src, True)
    items = [
        sym.Item(
            s.name,
            s.surface,
            s.frame,
            tuple(Grasp(g.centre, g.closing, g.approach) for g in s.grasps),
            tuple(np.zeros(3) for _ in s.grasps),
        )
        for s in src
    ]
    old = sym.RingTreatment(items, True)
    n_old = sum(len(i.grasps) for i in items)
    assert sum(len(m.grasps) for m in mine) > n_old
    from affordance_vla.affordance.category_map import build_field

    assert np.allclose(build_field(mine).total, old.cmap.total)


def test_target_is_on_the_handle_of_a_new_tall_thin_mug(sources):
    model = cat.build_model("mug_handle", sources)
    surf = mug(0.03, 0.13, 0.036, seed=9)  # tall, thin, longer handle
    t = model.target(to_geom(surf))
    assert t.point[0] > 0.03 and abs(t.point[1]) < 0.01  # on the +x handle
    assert abs(t.closing @ np.array([0, 1, 0.0])) > 0.95
    assert abs(t.approach @ t.closing) < 1e-6
    assert t.approach @ np.array([-1.0, 0, 0]) > 0.9
    assert t.path @ np.array([-0.6, 0, -0.8]) > 0.9


def test_near_restricts_the_peak_to_the_demonstrated_contact(sources):
    model = cat.build_model("mug_handle", sources)
    geom = to_geom(mug(0.04, 0.09, 0.03, seed=3))
    low = np.array([0.055, 0.0, 0.03])
    t = model.target(geom, near=low)
    assert np.linalg.norm(t.point - low) <= cat.SNAP_RADIUS_M + 1e-9


def test_target_moves_with_the_instance_pose_into_the_base_frame(sources):
    model = cat.build_model("mug_handle", sources)
    surf = mug(0.04, 0.09, 0.03, seed=4)
    g0, g1 = to_geom(surf, yaw=0.0), to_geom(surf, yaw=np.pi / 2)
    t = model.target(g0)
    assert np.allclose(t.in_base(g0)["point"], g0.to_base_point(t.point))
    a, b = t.in_base(g0)["closing"], t.in_base(g1)["closing"]
    assert abs(float(a @ b)) < 1e-6  # the closing line turned with the mug (y -> x)


def test_label_target_and_record_carry_the_category_source(sources):
    model = cat.build_model("mug_handle", sources)
    geom = to_geom(mug(0.04, 0.09, 0.03, seed=4))
    t = model.target(geom)
    lt = cat.to_label_target(model, t, geom, 1, "object:mug", 0.02)
    assert lt.source == "category:mug_handle"
    r = cat.to_record(model, t, geom, "object:mug")
    assert r.grasps[0].kind == "category:mug_handle" and r.frame == "base" and "units" in r.meta
    assert rec.Record.from_dict(r.to_dict()) == r


def test_drawer_part_frame_label_and_motion():
    rng = np.random.default_rng(0)
    bar = np.stack([np.zeros(300), rng.uniform(-0.06, 0.06, 300), 0.01 * rng.standard_normal(300)], 1)
    surf = Surface(bar, np.tile([0.0, 0.0, 1.0], (300, 1)))
    gr = tuple(
        CategoryGrasp(
            np.array([0.0, 0.01 * k, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([-1.0, 0, 0]), np.array([-1.0, 0, 0])
        )
        for k in range(-3, 4)
    )
    srcs = [CategorySource(f"h{i}", surf, cat.identity_frame(), gr, ()) for i in range(3)]
    model = cat.build_model("drawer_handle", srcs, motion_part=np.array([-1.0, 0, 0]))
    geom = cat.InstanceGeometry("h", surf, np.eye(3), np.array([2.0, 1.0, 0.8]), np.eye(3), np.zeros(3))
    t = model.target(geom)
    b = t.in_base(geom)
    assert np.allclose(b["motion"], [-1, 0, 0]) and abs(b["closing"][2]) > 0.99
    assert model.source == "category:drawer_handle"


def test_model_save_load_roundtrip(tmp_path, sources):
    model = cat.build_model("mug_handle", sources, width=0.09, hold_width=0.02, info={"n": 3})
    cat.save_model(model, tmp_path / "m.npz")
    again = cat.load_model(tmp_path / "m.npz")
    geom = to_geom(mug(0.04, 0.09, 0.03, seed=4))
    a, b = model.target(geom), again.target(geom)
    assert np.allclose(a.point, b.point) and again.width == 0.09 and again.info == {"n": 3}


def test_alignment_never_reads_the_grasps(sources):
    model = cat.build_model("mug_handle", sources)
    s = mug(0.04, 0.09, 0.05, seed=2)
    f1 = model.frame_for(to_geom(s))
    assert np.isclose(align.handle_reach(f1.point_to_category(s.points)), model.handle_reference, atol=1e-6)


def test_shape_params_of_a_mug():
    from affordance_vla.affordance.category_check import shape_params

    s = shape_params(mug(0.04, 0.09, 0.03).points, UP)
    assert np.isclose(s["height_m"], 0.09, atol=0.005)
    assert np.isclose(s["width_m"], 0.08, atol=0.005)  # across the handle direction: the body diameter
    assert np.isclose(s["length_m"], 0.04 + 0.04 + 0.03, atol=0.005)  # body plus the handle bar
    assert 0.02 < s["handle_reach_m"] < 0.04
