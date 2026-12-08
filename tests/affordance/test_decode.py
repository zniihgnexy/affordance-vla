"""Decode maps painted from known truth: the point, the closing line and the approach come back (S1-1)."""

import numpy as np
import pytest

from affordance_vla.affordance import geometry as geo
from affordance_vla.affordance.decode import DecodeConfig, decode_maps, find_peaks
from affordance_vla.affordance.labels import patchify
from affordance_vla.affordance.record import unit
from tests.affordance.synth import HANDLE, scene

P, L, A = np.array(HANDLE["point"]), unit(HANDLE["closing"]), unit(HANDLE["approach"])


def test_pixel_resolution_two_views_recovers_everything():
    cands = decode_maps(scene([HANDLE]))
    assert len(cands) == 1
    c = cands[0]
    assert np.linalg.norm(c.point - P) < 0.005
    assert geo.line_angle_deg(c.closing, L) < 1.0
    assert geo.angle_deg(c.approach, A) < 1.0
    assert c.kind == "drawer_handle" and "intersection" in c.rules["closing"]
    assert len(c.peaks) == 2


def test_one_view_uses_the_depth_normal_and_still_recovers_the_line():
    c = decode_maps(scene([HANDLE])[:1])[0]
    assert np.linalg.norm(c.point - P) < 0.005
    assert geo.line_angle_deg(c.closing, L) < 2.0
    assert "perpendicular to the approach" in c.rules["closing"]


def test_patch_grid_is_coarser_but_close():
    views = [patchify(v, 16, with_offset=True) for v in scene([HANDLE])]
    c = decode_maps(views)[0]
    assert np.linalg.norm(c.point - P) < 0.03
    assert geo.line_angle_deg(c.closing, L) < 10.0


def test_3d_layers_read_the_line_and_approach_directly():
    cfg = DecodeConfig(use_3d_layers=True)
    c = decode_maps(scene([HANDLE], with_3d=True)[:1], cfg)[0]
    assert geo.line_angle_deg(c.closing, L) < 0.5
    assert geo.angle_deg(c.approach, A) < 0.5
    assert c.rules["closing"] == "layer dir3d"


def test_ignored_cells_are_never_peaks_and_two_targets_give_two_candidates():
    other = dict(HANDLE, inst=2, kind="knob", point=[1.0, -0.25, 0.7], closing=[0, 0, 1], half_y=0.05, half_z=0.05)
    views = scene([HANDLE, other], ignore_centre=[1.0, 0.45, 0.9])
    cands = decode_maps(views)
    assert sorted(c.inst for c in cands) == [1, 2]
    assert all(c.confidence > 0.5 for c in cands)
    assert (find_peaks(views[0], DecodeConfig())) and all(
        views[0].inst[r, c] > 0 for r, c in find_peaks(views[0], DecodeConfig())
    )


def test_nothing_is_decoded_from_an_empty_map():
    views = scene([HANDLE])
    for v in views:
        v.score[:] = 0
    assert decode_maps(views) == []


def test_decoding_is_deterministic():
    a, b = decode_maps(scene([HANDLE])), decode_maps(scene([HANDLE]))
    assert np.array_equal(a[0].point, b[0].point) and np.array_equal(a[0].closing, b[0].closing)


def test_image_line_plane_normal_contains_the_true_line():
    cam = scene([HANDLE])[0].camera
    theta = geo.image_angle_of_line(cam, P[None], L)[0]
    n = geo.image_line_plane_normal(cam, P, theta)
    assert abs(n @ L) < 1e-6
    with pytest.raises(ValueError):
        geo.orthogonal_to(A, A)


def test_a_contact_on_the_hidden_side_is_recovered_by_triangulating_two_views():
    behind = dict(HANDLE, point=[1.03, 0.05, 0.9])  # 3 cm behind the wall: no camera can see it
    two = decode_maps(scene([behind]))[0]
    one = decode_maps(scene([behind])[:1])[0]
    assert np.linalg.norm(two.point - behind["point"]) < 0.005 and "triangulation" in two.rules["point"]
    assert np.linalg.norm(one.point - behind["point"]) > 0.02  # one view only sees the surface in front of it


def test_surface_mode_labels_mark_the_visible_surface_instead():
    from affordance_vla.affordance.labels import Target, paint_view
    from tests.affordance.synth import SIZE, make_camera, wall_depth

    cam = make_camera([0, 0.3, 1.4], [1.0, 0, 0.9])
    depth = wall_depth(cam)
    inst = np.ones((SIZE, SIZE), np.int32)
    t = Target(1, "k", np.array([1.03, 0.05, 0.9]), np.array([0, 0, 1.0]), np.array([1.0, 0, 0]), 0.02)
    vm = paint_view(cam, depth, inst, [t], mode="surface")
    assert vm.score.max() < 0.4  # the contact is 3 cm from every visible point: exp(-0.5 * (3/2)^2) = 0.32 at best
    assert paint_view(cam, depth, inst, [t], mode="ray").score.max() > 0.95  # the image heatmap peaks at its projection
    with pytest.raises(ValueError):
        paint_view(cam, depth, inst, [t], mode="nope")


def test_a_thin_handle_does_not_bias_the_peak_inward():
    thin = dict(HANDLE, half_y=0.10, half_z=0.004, point=[1.0, 0.05, 0.9 + 0.003])  # 8 mm tall, contact at its edge
    c = decode_maps(scene([thin]))[0]
    assert np.linalg.norm(c.point - np.array(thin["point"])) < 0.004
