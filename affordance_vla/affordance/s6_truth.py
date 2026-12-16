"""The category truth of a mug frame, rebuilt from a geometry dump, and the handle-only version of it (AFFO-82, S6-1; numpy).

Why this exists. The S5 benchmark truth of a mug frame is the peak of the category field of `category:mug_handle`
(`CategoryModel.target`). That field is the S4-1 *ring* map: a grasp on the body is repeated round the vertical axis and the map
is cut to the half of the body that faces the robot plus the handle zone (`category_map.window_by_robot`). On a mug whose handle
faces away from the robot the strongest score can lie on the body wall, so the "handle" truth is a body point. The audit
(`s6_1_audit.py`) shows it: the old frame's x axis is within ~15 degrees of the handle, the truth point is 50-60 degrees round
the body from it.

Three things here, all from files, no simulator:
- `old_truth_point`: the old truth, recomputed from the dump (equals the benchmark's `gt_contact_base` to < 1e-9 m);
- `aligned_frame`: the category frame turned so its x axis points at the handle measured in the mug's points (`s6_handle`);
- `handle_target`: the label read from the carried field **on the handle points only** (`fit.handle_mask` of the model's own
  surface sample), with the frame aligned to the handle. The directions (closing, approach, path) come out of the same region.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree

from affordance_vla.affordance import category as cat
from affordance_vla.affordance.category_map import carry
from affordance_vla.affordance.s6_handle import MugFit
from affordance_vla.plan import handle_align as align
from affordance_vla.plan.category_frame import CategoryFrame, fit_frame
from affordance_vla.sim.object_surface import Surface


def geometry(g: dict) -> cat.InstanceGeometry:
    """The `InstanceGeometry` of a dumped frame (`sim/s6_geom_dump.py` keys)."""
    surface = Surface(np.asarray(g["surface_points"], float), np.asarray(g["surface_normals"], float))
    return cat.InstanceGeometry(
        "obj", surface, g["rot"], g["pos"], g["base_rot"], g["base_pos"], np.asarray(g["up"], float), ""
    )


def old_truth_point(model: cat.CategoryModel, geom: cat.InstanceGeometry) -> np.ndarray:
    """The benchmark's truth point (robot base frame), the way `rc365_category.category_truth_record` makes it."""
    return model.target(geom).in_base(geom)["point"]


def aligned_frame(model: cat.CategoryModel, geom: cat.InstanceGeometry, azimuth_deg: float) -> CategoryFrame:
    """The mug's category frame with its x axis turned by `azimuth_deg` about the vertical axis (from the old x axis), the
    handle length aligned as `CategoryModel.frame_for` does."""
    old = fit_frame(geom.surface.points, geom.up)
    a = np.radians(azimuth_deg)
    x = np.cos(a) * old.rotation[0] + np.sin(a) * old.rotation[1]
    rotation = np.stack([x, np.cross(old.rotation[2], x), old.rotation[2]])
    frame = CategoryFrame(old.origin, rotation, old.scale)
    reach = align.handle_reach(align.instance_points(frame, geom.surface.points))
    return align.AlignedFrame(frame.origin, frame.rotation, frame.scale, align.length_warp(reach, model.handle_reference))


def carried_on(model: cat.CategoryModel, geom: cat.InstanceGeometry, frame: CategoryFrame, tree: cKDTree):
    """The field carried to `geom` through `frame` (no robot window)."""
    return carry(model.field, frame, geom.surface, tree=tree)


def handle_target(model: cat.CategoryModel, geom: cat.InstanceGeometry, fit: MugFit, tree: cKDTree | None = None):
    """The label read on the handle points only, with the frame aligned to the measured handle (see the module doc).
    Raises `ValueError` when the field scores nowhere on the handle."""
    tree = tree or cKDTree(model.field.points)
    frame = aligned_frame(model, geom, fit.handle_azimuth_deg)
    c = carried_on(model, geom, frame, tree)
    on_handle = fit.handle_mask(c.points)
    score = np.where(on_handle, c.score, 0.0)
    if score.max() <= 0:
        raise ValueError("the category field scores nowhere on the handle points")
    return cat.select_target(model, replace(c, score=score)), float(c.score.max()), float(score.max())


def rotated_target(model: cat.CategoryModel, geom: cat.InstanceGeometry, fit: MugFit, tree: cKDTree | None = None):
    """Diagnostic: only the frame turned to the handle, the ring window as in the old truth (no handle restriction)."""
    tree = tree or cKDTree(model.field.points)
    from affordance_vla.affordance.category_map import window_by_robot

    frame = aligned_frame(model, geom, fit.handle_azimuth_deg)
    c = window_by_robot(carried_on(model, geom, frame, tree), frame, geom.robot_in_body(), True)
    return cat.select_target(model, c)
