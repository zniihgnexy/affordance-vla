"""The frames of the S5 offline benchmark (AFFO-71, S5-2; simulator side, CPU, needs the robocasa365 env).

One frame = the first frame of an S4-0 episode (`VariantEnv.reset(seed)`, the frame a map is read from in the closed
loop): the two agent-view cameras (RGB, metric depth, intrinsics, base-frame pose), the geom ids of the pixels, the
mask of the target instance (for the known-target upper bound and for drawing only), the target's category-level truth
record (`category_truth_record`: score and drawing only, never an input of a prediction), and what the head of S3-2
needs to read the same frame (`s21_R`, `s21_t`, the pixel hash). The file layout is `s5_bench.FRAME_KEYS`.
"""

from __future__ import annotations

import json

import numpy as np

from affordance_vla.affordance import category as cat
from affordance_vla.affordance import category_check as chk
from affordance_vla.plan import handle_align as align
from affordance_vla.sim import rc365_category as rcc
from affordance_vla.sim import rc365_category_data as data
from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.rc365_afford_labels import base_pose
from affordance_vla.sim.rc365_map_frames import CAMERAS, SIZE, pixel_hash, render_views
from affordance_vla.sim.rc365_plan_oracle import PlanOracle, inner_env
from affordance_vla.sim.rc365_policy_io import LANGUAGE_KEY

MUG_NAME = "obj"


def target_name(venv, task: str, seed: int, obs: dict, stats: dict) -> str:
    """The scene name of the instance the episode acts on: the mug `obj`, or the drawer handle body the oracle picks."""
    if task != "OpenDrawer":
        return MUG_NAME
    oracle = PlanOracle(stats, task, "true")
    oracle.reset(venv, seed, obs)
    return inner_env(venv).sim.model.body_id2name(oracle.body)


def target_geoms(inner, name: str, is_mug: bool) -> np.ndarray:
    """Ids of the geoms of the target instance (a mug's body tree, a handle body and its sub-bodies)."""
    model = inner.sim.model
    body = model.body_name2id(inner.objects[name].root_body) if is_mug else model.body_name2id(name)
    bodies = set(data.subtree(model, body))
    return np.flatnonzero(np.isin(model.geom_bodyid, list(bodies)))


def truth_frame(inner, model: cat.CategoryModel, name: str) -> dict:
    """The instance's category frame in the robot base frame, for drawing and for checking a fitted frame (never an
    input): origin (m), the three axes (rows, unit), scale (1/m, 1/m, 1/m), the handle reach (category units) and the
    instance's shape numbers."""
    if model.is_mug:
        geom = data.object_geometry(inner, name)
    else:
        geom = data.part_geometry(inner, inner.sim.model.body_name2id(name))
    frame = model.frame_for(geom)
    out = {
        "frame_origin_base": geom.to_base_point(frame.origin),
        "frame_axes_base": np.stack([geom.to_base_vec(a) for a in frame.rotation]),
        "frame_scale": np.asarray(frame.scale, float),
        "shape": json.dumps(chk.shape_params(geom.surface.points, geom.up)),
    }
    if model.is_mug:
        out["handle_reach"] = align.handle_reach(align.instance_points(frame, geom.surface.points))
        out["handle_reference"] = float(model.handle_reference)
    return out


def export_frame(venv, variant, index: int, seed: int, model: cat.CategoryModel, stats: dict) -> dict:
    """Reset `venv` with `seed` and return the frame's arrays (see the module doc)."""
    obs, _ = venv.reset(seed=seed)
    inner = inner_env(venv)
    name = target_name(venv, variant.task, seed, obs, stats)
    views = render_views(inner)
    segs = [rc.render_view(inner, c, SIZE, seg=True)["geom"] for c in CAMERAS]
    geoms = target_geoms(inner, name, model.is_mug)
    rotation, position = base_pose(inner)
    desc = venv.describe()
    record = rcc.category_truth_record(inner, model, name, {"cell": variant.label, "seed": seed, "index": index})
    contact = np.asarray(record.grasp(record.selected).point, float)
    return {
        **views,
        "geom": np.stack(segs).astype(np.int32),
        "target_mask": np.stack([np.isin(s, geoms) for s in segs]),
        "s21_R": rotation,
        "s21_t": position,
        "gt_contact_base": contact,
        "gt_contact_world": rotation @ contact + position,
        **truth_frame(inner, model, name),
        "truth_record": json.dumps(record.to_dict()),
        "describe": json.dumps(desc, default=str),
        "target_name": name,
        "lang": str(obs[LANGUAGE_KEY]),
        "frame_sha": pixel_hash(views["rgb"]),
        "cell": variant.label,
        "task": variant.task,
        "seed": seed,
        "index": index,
    }
