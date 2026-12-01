"""Known-geometry checks of the interaction descriptor (AFFO-32): sampled surfaces, distances, interaction surface."""

import numpy as np
import pytest

from affordance_vla.plan import rc365_interaction as ia
from affordance_vla.sim import scene_points as sp


def _area(tris: np.ndarray) -> float:
    return float(0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1).sum())


def test_tessellated_primitives_have_the_exact_area_of_the_box_and_close_to_the_round_ones():
    assert _area(sp.box_triangles([0.1, 0.2, 0.3])) == pytest.approx(2 * (0.2 * 0.4 + 0.2 * 0.6 + 0.4 * 0.6))
    assert _area(sp.sphere_triangles(0.1)) == pytest.approx(4 * np.pi * 0.01, rel=0.02)
    side, caps = 2 * np.pi * 0.05 * 0.2, 2 * np.pi * 0.05**2
    assert _area(sp.cylinder_triangles(0.05, 0.1)) == pytest.approx(side + caps, rel=0.02)


def test_primitive_normals_point_outward():
    for tris in (sp.box_triangles([0.1, 0.2, 0.3]), sp.sphere_triangles(0.1), sp.cylinder_triangles(0.05, 0.1)):
        normal = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        real = np.linalg.norm(normal, axis=1) > 1e-9  # the poles of a tessellated sphere hold degenerate triangles
        assert ((normal * tris.mean(axis=1)).sum(axis=1)[real] > 0).all()


def test_crop_keeps_only_triangles_near_the_ball_and_cuts_a_huge_one_short():
    big = sp.plane_triangles(3.0, 3.0)  # a 6 m x 6 m floor
    cut = sp.crop_triangles(big, np.array([0.0, 0.0, 0.0]), 0.05)
    edges = np.linalg.norm(cut - np.roll(cut, -1, axis=1), axis=2)
    assert edges.max() <= sp.MAX_EDGE_M + 1e-9
    assert 0 < len(cut) < 2000
    assert len(sp.crop_triangles(big, np.array([0.0, 0.0, 1.0]), 0.05)) == 0  # a ball above the plane


def test_sampled_points_cover_the_area_inside_the_ball_with_the_requested_density():
    rng = np.random.default_rng(0)
    centre = np.array([0.0, 0.0, 0.0])
    tris = sp.crop_triangles(sp.plane_triangles(3.0, 3.0), centre, 0.1)
    points, normals = sp.sample_triangles(tris, 40000, rng)
    inside = np.linalg.norm(points - centre, axis=1) <= 0.1
    assert inside.sum() == pytest.approx(np.pi * 0.1**2 * 40000, rel=0.05)
    assert np.allclose(np.abs(normals[:, 2]), 1.0)


def test_finger_distance_is_the_distance_to_the_nearest_finger_point():
    fingers = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    d = ia.finger_distance(np.array([[0.0, 0.3, 0.0], [0.9, 0.0, 0.0]]), fingers)
    assert d == pytest.approx([0.3, 0.1])


def _plate(x: float, half: float = 0.05, spacing: float = 0.002) -> np.ndarray:
    axis = np.arange(-half, half + 1e-9, spacing)
    y, z = np.meshgrid(axis, axis, indexing="ij")
    return np.stack([np.full(y.size, x), y.ravel(), z.ravel()], axis=1)


def test_interaction_surface_is_the_mid_plane_between_a_finger_and_the_target():
    fingers, target = _plate(-0.04), _plate(0.04)
    points, to_target = ia.interaction_surface(fingers=fingers, target=target, extent=0.1, max_points=100000)
    assert len(points) > 100
    inner = (np.abs(points[:, 1:]) <= 0.03).all(axis=1)  # away from the plates' edges
    assert np.abs(points[inner, 0]).max() <= ia.IFACE_EPS_M / 2 + 1e-9  # the plane x = 0, within the tolerance
    # every vector points from the plane to the target plate: +x, about 4 cm long
    assert (to_target[inner, 0] > 0).all()
    assert np.linalg.norm(to_target[inner], axis=1).min() == pytest.approx(0.04, abs=ia.IFACE_EPS_M)


def test_interaction_surface_is_empty_without_a_target_or_fingers():
    pts, vec = ia.interaction_surface(np.zeros((0, 3)), _plate(0.0))
    assert pts.shape == (0, 3) and vec.shape == (0, 3)


def test_interaction_surface_at_touch_lies_on_the_contact_patch():
    # a finger plate 1 mm from the target plate: the surface is the slab between them, about 2 cm wide patch
    points, _ = ia.interaction_surface(_plate(0.0), _plate(0.001), extent=0.1, max_points=100000)
    inner = (np.abs(points[:, 1:]) <= 0.03).all(axis=1)
    assert inner.sum() > 100
    assert np.abs(points[inner, 0]).max() <= ia.IFACE_EPS_M


def _moment(n: int = 200) -> dict:
    rng = np.random.default_rng(1)
    pts = rng.uniform(-0.1, 0.1, (n, 3))
    pts = pts[np.linalg.norm(pts, axis=1) <= 0.1]
    k = len(pts)
    return {
        "points": pts,
        "normals": np.tile([0.0, 0.0, 1.0], (k, 1)),
        "is_target": np.arange(k) % 2 == 0,
        "finger_dist": np.linalg.norm(pts - [0.03, 0, 0], axis=1),
        "geom": np.zeros(k, dtype=np.int32),
        "iface_points": pts[:10],
        "iface_to_target": pts[:10] * 0.1,
    }


def test_crop_keeps_points_inside_the_smaller_radius_for_every_array():
    moment = _moment()
    cut = ia.crop(moment, 0.05)
    assert (np.linalg.norm(cut["points"], axis=1) <= 0.05).all()
    assert len(cut["points"]) == len(cut["normals"]) == len(cut["is_target"]) == len(cut["finger_dist"])
    assert len(cut["iface_points"]) == len(cut["iface_to_target"])


def test_distance_field_is_zero_on_the_surface_and_one_far_from_it():
    points = np.array([[0.0, 0.0, 0.0]])
    field = ia.distance_fields(points, np.array([True]), 0.1, 8)
    assert field.shape == (2, 8, 8, 8)
    assert (field[1] == 1.0).all()  # no non-target points at all
    assert field[0].min() < 0.5 and field[0].max() == 1.0


def test_point_set_pads_and_masks_and_flips_normals_towards_the_centre():
    moment = {**_moment(60), "normals": np.tile([1.0, 0.0, 0.0], (len(_moment(60)["points"]), 1))}
    out = ia.point_set(moment, 0.1, 128)
    n = int(out[:, 8].sum())
    assert out.shape == (128, 9) and 0 < n < 128
    pts = out[:n, :3]
    assert ((out[:n, 3:6] * pts).sum(axis=1) <= 1e-9).all()  # every normal points towards the origin
    assert (out[n:] == 0).all()
