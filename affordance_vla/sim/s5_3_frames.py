"""Training frames of the point-cloud head (AFFO-72, S5-3; simulator side, CPU, needs the robocasa365 env).

A demonstration is replayed to several steps before the contact (the scene does not move until the hand touches it, so
every such step shows the same target from a different robot pose); at each step the two agent-view cameras are rendered
at 224 px and labelled per pixel. The labels are those of S2-1 (a demonstrated instance and template instances) and of
S4-1 (category-level, for the mug and the drawer handle), but in `surface` mode: the score of a pixel is a function
of its
3D position, not of its position in the image (`labels.paint_view`, mode "surface"):

- per-demonstration labels (every task but M and D): exp(-d^2 / 2 sigma^2), d the 3D distance of the pixel's surface
  point to the instance's contact point, sigma 2 cm; closing line and approach are those of the instance's label;
- category labels (M: CoffeeSetupMug, D: OpenDrawer): the category field carried onto the instance's surface
  (`CategoryModel.carried`): the score, the closing line and the approach of the NEAREST surface sample of the instance.
Instances of other kinds are IGNORE in M and D frames (as in S4-1), unlabelled instances are IGNORE everywhere.

The file written per frame (`save_frame`) holds the inputs (`rgb`, `depth`, `K`, `T`: the keys of a benchmark frame) and
the labels (`score`, `dir6`, `appr`, `inst`), nothing else is needed to train.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from affordance_vla.affordance import category as cat
from affordance_vla.affordance.lift import lift_depth
from affordance_vla.affordance.record import unit
from affordance_vla.affordance.schema import sym6
from affordance_vla.sim import rc365_afford_scene as scene
from affordance_vla.sim import rc365_category as rcat
from affordance_vla.sim import robocasa365 as rc

CATEGORY_TASKS = ("CoffeeSetupMug", "OpenDrawer")  # M and D: category-level labels
FRAME_RULE = {"name": "step", "rule": "step"}


def pre_contact_steps(event_step: int, n: int, extra: tuple[int, ...] = ()) -> list[int]:
    """`n` evenly spaced steps over 0 .. event_step (both ends included), plus the steps of `extra`, sorted, unique."""
    even = np.linspace(0, int(event_step), min(n, int(event_step) + 1)).round().astype(int)
    return sorted({int(s) for s in even} | {int(e) for e in extra if 0 <= int(e) <= int(event_step)})


def surface_in_base(geom: cat.InstanceGeometry, points_body: np.ndarray) -> np.ndarray:
    """(N, 3) body-frame points -> robot base frame."""
    return ((points_body @ geom.rot.T) + geom.pos - geom.base_pos) @ geom.base_rot


def _unit_rows(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.where(n > 1e-9, v / np.maximum(n, 1e-9), 0.0)


def paint_category(view, geom: cat.InstanceGeometry, carried, inst_id: int) -> None:
    """Overwrite the labels of the pixels of instance `inst_id` in `view` (a `ViewMap`, base frame) with the carried
    category field at the nearest surface sample: score, closing line (sym6), approach. Pixels whose sample is untouched
    (no source grasp near it) get score 0 and no direction."""
    from scipy.spatial import cKDTree

    on = (view.inst == inst_id) & (view.depth > 0)
    if not on.any():
        return
    pts = lift_depth(view.camera, view.depth)[on]
    surface = surface_in_base(geom, carried.points)
    _, near = cKDTree(surface).query(pts)
    axis = _unit_rows(carried.axis[near] @ geom.rot.T @ geom.base_rot)
    appr = _unit_rows(carried.approach[near] @ geom.rot.T @ geom.base_rot)
    view.score[on] = carried.score[near].astype(np.float32)
    has = np.linalg.norm(axis, axis=-1) > 0
    d6 = np.zeros((len(near), 6), np.float32)
    d6[has] = sym6(axis[has])
    for k in range(6):
        view.dir3d[k][on] = d6[:, k]
    for k in range(3):
        view.appr3d[k][on] = appr[:, k]


def label_step(env, episode, event, task, cfg, meta, insts, nt, step, models) -> dict:
    """One labelled frame at `step` (a dict with `views`, `rgb`, `targets`, `info`)."""
    fr = {**FRAME_RULE, "name": f"s{step:04d}"}
    if task in CATEGORY_TASKS:
        sample = rcat.category_label_frame(env, episode, event, task, cfg, meta, insts, nt, step, fr, models)
        for tgt, ct, geom, inst in sample["made"]:
            model = models[rcat.KIND_OF[inst.kind]]
            carried = model.carried(geom)
            for view in sample["views"]:
                paint_category(view, geom, carried, inst.inst_id)
        return sample
    return scene.label_frame(env, episode, event, task, cfg, meta, insts, nt, step, fr)


def export_steps(env, episode, event, task, cfg, meta, templates, steps, models=None) -> list[dict]:
    """The labelled frames of one demonstration at `steps` (replayed in `env`, which must be reset to the episode by
    the caller or is reset here)."""
    rc.reset_to_episode(env, episode)
    nt = scene.named_truth(env, episode, event, task, cfg["surface_points"])
    insts = scene.enumerate_insts(env, episode, templates, nt.body, nt.kind, nt.role)
    return [label_step(env, episode, event, task, cfg, meta, insts, nt, s, models) for s in steps]


def frame_arrays(sample: dict) -> dict:
    """The arrays of the frame file: inputs, per-pixel labels (float16 where precision does not matter) and the
    named instance's contact for drawing and checking."""
    views = sample["views"]
    named = sample["record"].grasps[0]
    return {
        "rgb": np.stack(sample["rgb"]).astype(np.uint8),
        "depth": np.stack([v.depth for v in views]).astype(np.float32),
        "K": np.stack([v.camera.K for v in views]).astype(np.float64),
        "T": np.stack([v.camera.T_base_cam for v in views]).astype(np.float64),
        "score": np.stack([v.score for v in views]).astype(np.float16),
        "dir6": np.stack([v.dir3d for v in views]).astype(np.float16),
        "appr": np.stack([v.appr3d for v in views]).astype(np.float16),
        "inst": np.stack([v.inst for v in views]).astype(np.int16),
        "named_point": np.asarray(named.point, np.float64),
        "named_closing": unit(np.asarray(named.closing, float)),
        "named_approach": unit(np.asarray(named.approach, float)),
        "info": json.dumps(sample["info"], default=float),
    }


def save_frame(sample: dict, path: Path | str) -> None:
    np.savez_compressed(path, **frame_arrays(sample))
