"""S6-1 (AFFO-82): the handle-only truth and the aligned frame on a toy mug category (no simulator, no NAS files)."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

from affordance_vla.affordance import category as cat
from affordance_vla.affordance.category_map import CategoryGrasp, CategorySource
from affordance_vla.affordance.s6_audit import mug_fit, to_body
from affordance_vla.affordance.s6_truth import aligned_frame, geometry, handle_target, old_truth_point
from affordance_vla.plan.category_frame import fit_frame
from tests.affordance.test_category import UP, handle_grasp, mug, to_geom

RADIUS, HEIGHT = 0.04, 0.09


def body_grasp(angle_deg: float) -> CategoryGrasp:
    a = np.radians(angle_deg)
    radial = np.array([np.cos(a), np.sin(a), 0.0])
    return CategoryGrasp(
        RADIUS * radial + np.array([0, 0, HEIGHT * 0.5]),
        np.array([-np.sin(a), np.cos(a), 0.0]),
        -radial,
        np.array([-0.6 * radial[0], -0.6 * radial[1], -0.8]),
    )


def source_with_body_grasps(name: str, seed: int) -> CategorySource:
    s = mug(RADIUS, HEIGHT, 0.03, seed=seed)
    grasps = (handle_grasp(RADIUS, HEIGHT, 0.03), *[body_grasp(a) for a in (100, 140, 180, 220, 260)])
    return CategorySource(name, s, fit_frame(s.points, UP), grasps, ())


@pytest.fixture(scope="module")
def model():
    return cat.build_model("mug_handle", [source_with_body_grasps(n, i) for i, n in enumerate("abc")])


def dump_of(geom: cat.InstanceGeometry) -> dict:
    return {"surface_points": geom.surface.points, "surface_normals": geom.surface.normals, "rot": geom.rot, "pos": geom.pos,
            "base_rot": geom.base_rot, "base_pos": geom.base_pos, "up": geom.up, "dense_points": geom.surface.points}


def test_geometry_of_a_dump_is_the_instance_geometry():
    geom = to_geom(mug(RADIUS, HEIGHT, 0.03, seed=5))
    again = geometry(dump_of(geom))
    assert np.array_equal(again.surface.points, geom.surface.points) and np.allclose(again.robot_in_body(), geom.robot_in_body())


def test_aligned_frame_turns_the_x_axis_about_the_vertical():
    geom = to_geom(mug(RADIUS, HEIGHT, 0.03, seed=5))
    old = fit_frame(geom.surface.points, geom.up)

    class Ref:
        handle_reference = 0.8

    same = aligned_frame(Ref, geom, 0.0)
    quarter = aligned_frame(Ref, geom, 90.0)
    assert np.allclose(same.rotation, old.rotation)
    assert np.allclose(quarter.rotation[0], old.rotation[1]) and np.allclose(quarter.rotation[2], old.rotation[2])
    assert np.allclose(quarter.rotation @ quarter.rotation.T, np.eye(3))


def test_the_old_truth_can_sit_on_the_body_and_the_handle_truth_is_on_the_handle(model):
    geom = to_geom(mug(RADIUS, HEIGHT, 0.03, seed=11))
    g = dump_of(geom)
    fit = mug_fit(g)
    old = to_body(g, old_truth_point(model, geom))
    assert np.hypot(old[0], old[1]) < RADIUS * 1.15 and old[0] < 0.03  # the ring map put it on the body wall, not the bar
    target, field_peak, handle_peak = handle_target(model, geom, fit, cKDTree(model.field.points))
    bar = geom.surface.points[-120:]
    assert np.linalg.norm(bar - target.point, axis=1).min() < 0.005
    assert handle_peak <= field_peak and 0 < target.score <= 1
