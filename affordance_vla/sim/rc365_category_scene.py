"""S4-0 scenes labelled at category level, with no demonstration (AFFO-63, S4-1, round 2; server, CPU only).

A scene of an S4-0 condition (`rc365_variants.VariantEnv`) has the mug / the drawer handle the policy will meet and
no demonstration at all. `label_scene` reads the category-level label of its instance through the test-time truth
function (`rc365_category.category_truth_record`), draws the two camera views with the label painted on them, and
measures the label against the instance's geometry (`affordance.category_geom`). Nothing here reads a demonstration,
and nothing changes the alignment of the method.

Files of one scene (`save_scene`), under `<root>/<cell>/scene_<i>/`: `far/` (view maps, rgb, `targets.json`, the
layout `viz.category_pages.load_frame` reads), `category_event.npz` (the label as `event_arrays` writes it, without the
demonstrated fields: `load_event` reads it), `numbers.json` (seed, instance, record, geometry numbers).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from affordance_vla.affordance import category as cat
from affordance_vla.affordance import category_geom as geom_numbers
from affordance_vla.affordance import io as aio
from affordance_vla.affordance.labels import paint_view
from affordance_vla.sim import rc365_afford_scene as scene
from affordance_vla.sim import rc365_category as rcat
from affordance_vla.sim.rc365_afford_labels import base_pose, camera_in_base
from affordance_vla.sim.rc365_variants import Variant

KIND_OF_PLATFORM = {"M": "mug_handle", "D": "drawer_handle"}
INST_KIND = {"mug_handle": "object:mug", "drawer_handle": "drawer_handle"}
MUG_KEY = "obj"


def handle_variant(handle: str) -> Variant:
    """The `D` condition of one registered handle model (every scene of it carries that handle)."""
    return Variant(name=handle, platform="D", task="OpenDrawer", category=None, handles=(handle,))


def drawer_handle_body(inner) -> int:
    """Body id of the target drawer's handle (the drawer's own prefix, a `..._handle..._main` body)."""
    model = inner.sim.model
    prefix = inner.drawer.naming_prefix
    for body in range(model.nbody):
        name = model.body_id2name(body) or ""
        if name.startswith(prefix) and "handle" in name and name.endswith("_main"):
            return body
    raise LookupError(f"no handle body under {prefix}")


def target_instance(inner, kind: str) -> scene.Inst:
    """The instance the policy is asked to act on, as the first (id 1) `Inst` of the scene."""
    m = inner.sim.model
    if kind == "mug_handle":
        body = m.body_name2id(inner.objects[MUG_KEY].root_body)
        inst = scene.Inst(MUG_KEY, body, INST_KIND[kind], "object", None)
    else:
        body = drawer_handle_body(inner)
        inst = scene.Inst(m.body_id2name(body), body, INST_KIND[kind], "part", None)
    inst.inst_id = 1
    inst.bodies = scene._subtree_bodies(m, body)
    inst.geoms = scene._geoms_of(m, inst.bodies)
    return inst


def _other_geoms(inner, inst: scene.Inst) -> np.ndarray:
    """Geoms of the other part-like bodies and objects of the scene: IGNORE in the maps (no template here)."""
    others = scene.enumerate_insts(
        inner, {"ep_meta": inner.get_ep_meta()}, {"parts": {}, "objects": {}}, inst.body, inst.kind, inst.role
    )[1:]
    ids = [i.geoms for i in others]
    return np.unique(np.concatenate(ids)) if ids else np.zeros(0, int)


def painted_views(inner, model: cat.CategoryModel, inst: scene.Inst, cfg: dict):
    """The two camera views with the category label of `inst` painted (and the rgb), plus the (target, geometry)."""
    rb, tb = base_pose(inner)
    cams = [camera_in_base(inner, c, cfg["image_size"]) for c in cfg["cameras"]]
    rend = scene.render_ids(inner, cams, {1: inst.geoms}, _other_geoms(inner, inst), cfg["image_size"])
    made = rcat.category_targets(inner, {model.kind: model}, [inst], rb, tb, cfg["sigma_m"], {})
    targets = [x[0] for x in made]
    views = [
        paint_view(c, r["depth"], r["inst"], targets, True, cfg.get("label_mode", "ray"), bool(cfg.get("cdepth")), True)
        for c, r in zip(cams, rend)
    ]
    return views, [r["rgb"] for r in rend], made[0][1], made[0][2], [int((r["inst"] == 1).sum()) for r in rend]


def geometry_numbers(model: cat.CategoryModel, geom: cat.InstanceGeometry, t: cat.CategoryTarget, motion) -> dict:
    """The demo-independent numbers of one label (see `category_geom`); `motion`: the scene's slide joint (drawer)."""
    out = geom_numbers.part_numbers(model.kind, geom.surface.points, geom.up, t.centre, t.point, t.closing)
    if motion is not None:
        lo, hi = motion.q_range
        # `motion.axis` is the joint axis in the base frame; the label's motion direction is `t.motion` (body frame)
        direction = t.in_base(geom)["motion"]
        out |= geom_numbers.motion_numbers(direction, np.asarray(motion.axis), motion.open_sign, motion.q, lo, hi)
    return out


def label_scene(venv, seed: int, model: cat.CategoryModel, cfg: dict) -> dict:
    """Reset `venv` to `seed` and label its instance: everything `save_scene` writes."""
    venv.reset(seed=seed)
    inner = venv.raw
    inst = target_instance(inner, model.kind)
    views, rgb, t, geom, pixels = painted_views(inner, model, inst, cfg)
    motion = None
    if inst.role == "part":
        motion = rcat._joint_motion(inner, geom, inst.body, t.in_base(geom)["motion"])
    numbers = geometry_numbers(model, geom, t, motion)
    carried = model.carried(geom)
    keep = np.arange(0, len(carried.points), 2)
    in_base = t.in_base(geom)
    point = np.asarray(in_base["point"], float)
    event = {
        "event_step": np.int64(0),
        "point_per_step": point[None],
        "closing": np.asarray(in_base["closing"], float),
        "approach": np.asarray(in_base["path"], float),
        "motion": np.asarray(in_base["motion"], float),
        "surface_base": ((carried.points[keep] @ geom.rot.T + geom.pos - geom.base_pos) @ geom.base_rot).astype(
            np.float32
        ),
        "surface_score": carried.score[keep].astype(np.float16),
        "shape": np.array(json.dumps(_shape(geom))),
    }
    return {
        "views": views,
        "rgb": rgb,
        "event": event,
        "numbers": {
            "seed": int(seed),
            "variant": venv.variant.label,
            "scene": venv.describe(),
            "instance": inst.name,
            "peak_score": float(t.score),
            "target_pixels": pixels,
            "label_point_base": point.tolist(),
            **numbers,
        },
    }


def _shape(geom: cat.InstanceGeometry) -> dict:
    from affordance_vla.affordance import category_check as chk

    return chk.shape_params(geom.surface.points, geom.up)


def save_scene(sample: dict, root: Path) -> None:
    """Write one scene in the layout `viz.category_scene_pages` reads (see the module docstring)."""
    import cv2

    root = Path(root)
    far = root / "far"
    far.mkdir(parents=True, exist_ok=True)
    for v, rgb in zip(sample["views"], sample["rgb"]):
        aio.save_view(v, far / f"view_{v.camera.name}.npz")
        cv2.imwrite(str(far / f"rgb_{v.camera.name}.png"), rgb[..., ::-1])
    (far / "targets.json").write_text(json.dumps({"label_source": "category", "no_demonstration": True}))
    np.savez_compressed(root / "category_event.npz", **sample["event"])
    (root / "numbers.json").write_text(json.dumps(sample["numbers"], indent=1, default=float))
