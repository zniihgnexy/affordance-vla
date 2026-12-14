"""RoboCasa365 adapter of the category-level labels, the scene side (AFFO-63, S4-1).

- `category_truth_record(env, model, name)`: the test-time truth. Input: a live environment (instances and their
  poses at the current state) and the instance's name (a scene object such as the mug `obj`, or a handle body);
  output: the instance's category-level `interaction_record/v1`, robot base frame, source `category:<kind>`. No
  demonstration is read; for a drawer handle the motion is the joint of the instance in the scene. This is what
  stage 5 gives I-GT and K-GT as the plan on S4-0's new conditions.
- `category_label_frame(...)`: one labelled frame of a demonstration (maps of both cameras, the record of the
  demonstrated target, every category-labelled instance in view), the counterpart of
  `rc365_afford_scene.label_frame` with `source = category:<kind>` instead of `demo` / `template`.
- `event_arrays(...)`: the per-demonstration label (the fields of the plan table of AFFO-20) of an episode or of a
  counterfactual one.

The `demo` and `template` code paths are not touched.
"""

from __future__ import annotations

import json

import numpy as np

from affordance_vla.affordance import category as cat
from affordance_vla.affordance import category_check as chk
from affordance_vla.affordance.labels import paint_view
from affordance_vla.affordance.record import Motion, canonical_line, unit
from affordance_vla.affordance.schema import IGNORE
from affordance_vla.sim import rc365_afford_scene as scene
from affordance_vla.sim import rc365_category_data as data
from affordance_vla.sim import rc365_scan as scan
from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.rc365_afford_labels import _body_pose, _visibility, base_pose, camera_in_base, tip_gap

KIND_OF = {"object:mug": "mug_handle", "drawer_handle": "drawer_handle"}  # labelled kind -> category model kind


def geometry(env, inst) -> cat.InstanceGeometry:
    """An `rc365_afford_scene.Inst` (part or object) as a geometry in the current state."""
    if inst.role == "object":
        return data.object_geometry(env, inst.name)
    g = data.part_geometry(env, inst.body)
    return g


def _joint_motion(env, geom: cat.InstanceGeometry, body: int, direction_base: np.ndarray) -> Motion | None:
    """The slide joint above a part, in the base frame; the open sign is read from the category direction."""
    m, d = env.sim.model, env.sim.data
    joint = scan._joint_above(m, body)
    if joint is None or int(m.jnt_type[joint]) != scan.SLIDE:
        return None
    axis = unit(geom.base_rot.T @ d.xaxis[joint])
    sign = 1.0 if float(axis @ direction_base) >= 0 else -1.0
    lo, hi = (float(x) for x in m.jnt_range[joint])
    q = float(d.qpos[m.jnt_qposadr[joint]])
    return Motion(
        "slide",
        m.joint_id2name(joint),
        axis.tolist(),
        (geom.base_rot.T @ (d.xanchor[joint] - geom.base_pos)).tolist(),
        sign,
        q,
        hi if sign > 0 else lo,
        [lo, hi],
    )


def category_truth_record(env, model: cat.CategoryModel, name: str, meta: dict | None = None):
    """The category-level record of one instance in the current environment state.

    `name`: for a mug (`model.kind == "mug_handle"`) the key in `env.objects`; for a drawer handle the body name.
    Frames and units: robot base frame, metres, unit vectors (see `category.UNITS`)."""
    m = env.sim.model
    if model.is_mug:
        geom, role, body = data.object_geometry(env, name), "object:mug", None
    else:
        body = m.body_name2id(name)
        geom, role = data.part_geometry(env, body), "drawer_handle"
    t = model.target(geom)
    motion = None
    if body is not None:
        motion = _joint_motion(env, geom, body, t.in_base(geom)["motion"])
    mm = {"scene_instance": name, **(meta or {})}
    return cat.to_record(model, t, geom, role, motion, mm)


def category_targets(
    env,
    models: dict[str, cat.CategoryModel],
    insts,
    rb,
    tb,
    sigma_m: float,
    near: dict[int, np.ndarray],
    exact: bool = False,
):
    """(Target, CategoryTarget, geometry) for every instance of a category kind in `insts`; `near[inst_id]` (body frame)
    is the demonstrated contact of the demonstrated instance (see `category.SNAP_RADIUS_M`)."""
    out = []
    for i in insts:
        kind = KIND_OF.get(i.kind or "")
        if kind is None or kind not in models:
            continue
        g = geometry(env, i)
        t = models[kind].target(g, near=near.get(i.inst_id), at=near.get(i.inst_id) if exact else None)
        out.append((cat.to_label_target(models[kind], t, g, i.inst_id, i.kind, sigma_m), t, g, i))
    return out


def category_label_frame(env, episode, event, task, cfg, meta, insts, nt, step, fr, models):
    """One frame of a demonstration labelled at category level. Same outputs as `rc365_afford_scene.label_frame`:
    views, rgb, the demonstrated record, every target row. Instances of other kinds are IGNORE (no template here)."""
    rc.set_state(env, episode["states"][step])
    rb, tb = base_pose(env)
    cams = [camera_in_base(env, c, cfg["image_size"]) for c in cfg["cameras"]]
    for i in insts:
        if KIND_OF.get(i.kind or "") not in models:
            i.kind = None
    labelled = [i for i in insts if i.kind]
    unlabelled = [i for i in insts if not i.kind]
    ignore = np.unique(np.concatenate([i.geoms for i in unlabelled])) if unlabelled else np.zeros(0, int)
    rend = scene.render_ids(env, cams, {i.inst_id: i.geoms for i in labelled}, ignore, cfg["image_size"])
    pixels = {i.inst_id: [int((r["inst"] == i.inst_id).sum()) for r in rend] for i in labelled}
    keep = [i for i in labelled if i.inst_id == 1 or max(pixels[i.inst_id]) >= cfg.get("min_pixels", 16)]
    for i in labelled:
        if i not in keep:
            for r in rend:
                r["inst"][r["inst"] == i.inst_id] = IGNORE
    rot_f, pos_f = _body_pose(env, nt.body)
    near = {1: nt.contact_t}
    made = category_targets(env, models, keep, rb, tb, cfg["sigma_m"], near, bool(cfg.get("exact_contact")))
    targets = [x[0] for x in made]
    views = [
        paint_view(c, r["depth"], r["inst"], targets, True, cfg.get("label_mode", "ray"), bool(cfg.get("cdepth")), True)
        for c, r in zip(cams, rend)
    ]
    frame_meta = {
        **meta,
        "frame": fr["name"],
        "frame_rule": fr["rule"],
        "frame_step": int(step),
        "event_step": int(event["step"]),
        "units": "m",
        "kind": nt.kind,
        "task": task,
        "n_targets": len(targets),
        "label_source": "category",
    }
    rows, named_record = [], None
    for tgt, ct, geom, inst in made:
        named = inst.inst_id == 1
        model = models[KIND_OF[inst.kind]]
        vis = _visibility(cams, rend, tgt.point, inst.inst_id)
        motion = None
        if inst.role == "part":
            motion = _joint_motion(env, geom, inst.body, ct.in_base(geom)["motion"])
        record = cat.to_record(model, ct, geom, inst.kind, motion, {"named": named})
        record.meta |= {"gap_m": tip_gap(env)}
        named_record = record if named else named_record
        rows.append(
            {
                "inst": inst.inst_id,
                "kind": inst.kind,
                "source": tgt.source,
                "named": named,
                "body": inst.name,
                "record": record.to_dict(),
                "target_pixels": pixels[inst.inst_id],
                **{k: vis[k] for k in ("contact_visible", "contact_depth_gap_m", "contact_on_target")},
            }
        )
    first = rows[0]
    named_record.meta |= frame_meta | {k: first[k] for k in ("target_pixels", "contact_visible")}
    return {
        "views": views,
        "rgb": [r["rgb"] for r in rend],
        "record": named_record,
        "targets": rows,
        "info": frame_meta | {"contact_visible": first["contact_visible"]},
        "frame": fr["name"],
        "made": made,
        "base": (rb, tb),
    }


STEP_KEYS = ("centre", "point", "closing", "approach", "path", "motion")


def per_step_labels(env, states, body: int, name: str, target: cat.CategoryTarget) -> dict:
    """The body-frame category target in the robot base frame at every state: dict of (T, 3) arrays."""
    out = {k: [] for k in STEP_KEYS}
    for state in states:
        rc.set_state(env, state)
        rot, pos = _body_pose(env, body)
        rb, tb = base_pose(env)
        in_base = target.in_base(cat.InstanceGeometry(name, None, rot, pos, rb, tb))
        for k in STEP_KEYS:
            out[k].append(in_base[k])
    return {k: np.asarray(v) for k, v in out.items()}


def event_arrays(
    env,
    states,
    ev: int,
    inst,
    model: cat.CategoryModel,
    near: np.ndarray,
    rel: np.ndarray,
    gripper: np.ndarray,
    demo: dict | None = None,
    exact: bool = False,
) -> tuple[dict, cat.CategoryTarget]:
    """The per-episode label: the category target at step `ev` (snapped to `near`, body frame), its base-frame value at
    every step (`*_per_step`, the coverage), and the event fields of the plan table (`kind, contact, approach,
    closing, motion, turn, event_step, rel, gripper`; stage 5 builds the plan vectors from them)."""
    rc.set_state(env, states[ev])
    geom = geometry(env, inst)
    target = model.target(geom, near=near, at=near if exact else None)
    carried = model.carried(geom)
    keep = np.arange(0, len(carried.points), 2)
    per = per_step_labels(env, states, inst.body, inst.name, target)
    arrays = {
        "kind": "grasp" if model.is_mug else "slide",
        "contact": per["centre"][ev],
        "approach": per["path"][ev],
        "closing": np.asarray(canonical_line(per["closing"][ev])),
        "motion": per["motion"][ev],
        "turn": np.zeros(3),
        "event_step": ev,
        "rel": rel,
        "gripper": gripper,
        **{f"{k}_per_step": per[k] for k in ("point", "centre", "closing", "path", "motion")},
        "approach_axis_per_step": per["approach"],
        "body_point": target.point,
        "body_centre": target.centre,
        "body_closing": target.closing,
        "body_approach": target.approach,
        "body_path": target.path,
        "peak_score": target.score,
        "steps": len(states),
        "surface_base": ((carried.points[keep] @ geom.rot.T + geom.pos - geom.base_pos) @ geom.base_rot).astype(
            np.float32
        ),
        "surface_score": carried.score[keep].astype(np.float16),
        "shape": json.dumps(chk.shape_params(geom.surface.points, geom.up)),
    }
    if demo is not None:  # the demonstration's own contact, closing line and approach, base frame at the event
        arrays |= {
            "demo_contact_base": geom.to_base_point(demo["contact"]),
            "demo_closing_base": unit(geom.to_base_vec(demo["closing"])),
            "demo_approach_base": unit(geom.to_base_vec(demo["approach"])),
        }
    return arrays, target


TASK_KIND = {"CoffeeSetupMug": "mug_handle", "OpenDrawer": "drawer_handle"}


def label_episode(env, episode, event, task, cfg, models, templates, meta, target_dir, rel, gripper) -> dict:
    """Label one (demonstrated or counterfactual) episode at category level and write it under `target_dir`: the frames
    `cfg["frames"]` (`scene.save_frame` layout) and `category_event.npz` (`event_arrays` plus the demonstrated
    instance's own contact, closing and approach). Returns the row of the coverage table."""
    from pathlib import Path

    rc.reset_to_episode(env, episode)
    nt = scene.named_truth(env, episode, event, task, cfg["surface_points"])
    insts = scene.enumerate_insts(env, episode, templates, nt.body, nt.kind, nt.role)
    named = insts[0]
    target_dir = Path(target_dir)
    frames = []
    for fr in cfg["frames"]:
        if fr["rule"] == "far":
            step, dist, rule = scene.far_step(env, episode, event, nt.body, nt.contact_t, fr["min_dist_m"])
            fr = {**fr, "rule": rule, "distance_m": dist}
        else:
            step = max(0, int(event["step"]) - int(fr["lead_steps"]))
        sample = category_label_frame(env, episode, event, task, cfg, meta, insts, nt, step, fr, models)
        scene.save_frame(sample, target_dir / sample["frame"])
        frames.append(fr["name"])
    demo = {"contact": nt.contact_t, "closing": nt.closing_t, "approach": nt.approach_t}
    arrays, t = event_arrays(
        env,
        episode["states"],
        int(event["step"]),
        named,
        models[TASK_KIND[task]],
        nt.contact_t,
        rel,
        gripper,
        demo,
        bool(cfg.get("exact_contact")),
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target_dir / "category_event.npz",
        **arrays,
        demo_contact_body=nt.contact_t,
        demo_closing_body=nt.closing_t,
        demo_approach_body=nt.approach_t,
        hold_width=nt.hold_width,
    )
    return {
        "frames": frames,
        "steps": len(episode["states"]),
        "event_step": int(event["step"]),
        "peak_score": t.score,
        "demo_to_label_point_cm": float(np.linalg.norm(t.point - nt.contact_t) * 100),
        "hold_width": nt.hold_width,
        "instance": named.name,
    }
