"""RoboCasa365 adapter, v3: label every labelled-kind instance in view, at several frames of a demonstration (AFFO-52).

`rc365_afford_labels.build_sample` (v2) labels only the instance the demonstration touches and marks everything else
IGNORE. A map head learns "where to act" only if every place to act on in the picture has a label, so this module
labels all of them:

- instances: the four part kinds (drawer handle, door handle, stove knob, faucet handle: every such body of the scene)
  and every scene object whose category has a template; each gets an id; the demonstrated one is id 1;
- where to act on them: the demonstrated target keeps the contact, closing line and approach read from the
  demonstration (`source = "demo"`); the others are placed from the kind's template (`source = "template"`,
  `rc365_afford_templates.py`), the contact snapped to the instance's visual surface;
- what is in view: an instance is labelled if it has `min_pixels` pixels in at least one view (and the demonstrated one
  always); it is painted only in the views where it has pixels; what could be labelled but is not (too few pixels, no
  template, other handles and knobs) is IGNORE, never a negative;
- frames: each entry of `cfg["frames"]` is a step of the demonstration: `far` (the last step before the contact at
  which the gripper centre is still `min_dist_m` from the demonstrated contact point; step 0 if it never is) and
  `lead` (a fixed number of steps before the contact, as v2).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from affordance_vla.affordance import record as rec
from affordance_vla.affordance.labels import Target, paint_view
from affordance_vla.affordance.record import Grasp, Part, Record, unit
from affordance_vla.affordance.schema import BACKGROUND, IGNORE
from affordance_vla.sim import rc365_scan as scan
from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.rc365_afford_labels import (
    BASE_BODY,
    FAR_M,
    KIND_OF_TASK,
    Frames,
    _body_pose,
    _model_name,
    _motion,
    _subtree_bodies,
    _visibility,
    base_pose,
    camera_in_base,
    surface_in_frame,
    surface_world,
    tip_gap,
)
from affordance_vla.sim.rc365_afford_templates import KNOB_KIND

KNOB = re.compile(r"stove.*knob_(front|rear)_")  # the burner knobs (not the oven's temperature / time, not a toaster's)
FAUCET = re.compile(r"^sink.*_handle$")
TEMPLATE_SURFACE_POINTS = 1000  # surface samples per template instance (the snap target of its contact point)


@dataclass
class Inst:
    """One thing that may be labelled: a part body or a scene object."""

    name: str
    body: int
    kind: str | None  # None: part-like but of no labelled kind (IGNORE)
    role: str  # "part" or "object"
    template: dict | None
    bodies: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    geoms: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    inst_id: int = 0


def part_kind(name: str, joint_type: int) -> str | None:
    """The labelled kind of a handle / knob body, from its name and the type of the joint that moves it."""
    if KNOB.search(name):
        return KNOB_KIND
    if FAUCET.search(name):
        return "faucet_handle"
    if "door_handle" in name:
        return "drawer_handle" if joint_type == scan.SLIDE else "door_handle"
    return None


def _geoms_of(model, bodies: np.ndarray) -> np.ndarray:
    return np.flatnonzero(np.isin(model.geom_bodyid, bodies))


def enumerate_insts(
    env, episode: dict, templates: dict, named_body: int, named_kind: str, named_role: str
) -> list[Inst]:
    """Every part-like body and every scene object, the demonstrated one first (id 1), the rest in name order."""
    m = env.sim.model
    cats = {c["name"]: (c.get("info") or {}).get("cat") for c in episode["ep_meta"].get("object_cfgs", [])}
    found: list[Inst] = []
    for b in range(m.nbody):
        name = m.body_id2name(b) or ""
        if not scan.PART_BODY.search(name) or name.startswith(("robot0", scan.GRIPPER)):
            continue
        joint = scan._joint_above(m, b)
        kind = part_kind(name, int(m.jnt_type[joint])) if joint is not None else None
        tpl = templates["parts"].get(kind) if kind else None
        found.append(Inst(name, b, kind if tpl else None, "part", tpl))
    for name, obj in env.objects.items():
        cat = cats.get(name)
        tpl = templates["objects"].get(cat) if cat else None
        found.append(Inst(name, m.body_name2id(obj.root_body), f"object:{cat}" if tpl else None, "object", tpl))
    named = next((i for i in found if i.body == named_body), None)
    if named is None:  # the demonstrated body is not of a kind this module knows: still label it
        named = Inst(m.body_id2name(named_body), named_body, named_kind, named_role, None)
        found.append(named)
    named.kind = named_kind
    others = sorted((i for i in found if i is not named), key=lambda i: i.name)
    insts = [named, *others]
    for k, inst in enumerate(insts, start=1):
        inst.inst_id = k
        inst.bodies = _subtree_bodies(m, inst.body)
        inst.geoms = _geoms_of(m, inst.bodies)
    return insts


def far_step(env, episode: dict, event: dict, named_body: int, contact_t: np.ndarray, min_dist_m: float):
    """(step, distance, rule): the last step up to the contact at which the gripper centre is `min_dist_m` or more from
    the demonstrated contact point (moved with the part); step 0, rule "first_frame", if it never is."""
    rig = scan.Rig(env)
    d = float("nan")
    for t in range(int(event["step"]), -1, -1):
        rc.set_state(env, episode["states"][t])
        rot, pos = _body_pose(env, named_body)
        d = float(np.linalg.norm(rig.gripper_pose()["grasp_centre"] - (rot @ contact_t + pos)))
        if d >= min_dist_m:
            return t, d, "far"
    return 0, d, "first_frame"


def gripper_distance(env, named_body: int, contact_t: np.ndarray) -> float:
    rot, pos = _body_pose(env, named_body)
    centre = scan.Rig(env).gripper_pose()["grasp_centre"]
    return float(np.linalg.norm(centre - (rot @ contact_t + pos)))


def render_ids(env, cams, id_geoms: dict[int, np.ndarray], other_geoms: np.ndarray, size: int) -> list[dict]:
    """Per camera: rgb, depth (0 where there is no geometry) and the id image (instance ids, IGNORE, BACKGROUND)."""
    out = []
    for cam in cams:
        v = rc.render_view(env, cam.name, size, depth=True, seg=True)
        depth = np.where((v["geom"] >= 0) & (v["depth"] < FAR_M), v["depth"], 0.0).astype(np.float32)
        inst = np.full((size, size), BACKGROUND, np.int32)
        inst[np.isin(v["geom"], other_geoms)] = IGNORE
        for k, geoms in id_geoms.items():
            inst[np.isin(v["geom"], geoms)] = k
        out.append({"rgb": v["rgb"], "depth": depth, "inst": inst})
    return out


def _orthogonal(approach: np.ndarray, closing: np.ndarray) -> np.ndarray:
    a = approach - float(approach @ closing) * closing
    return unit(a) if np.linalg.norm(a) > 1e-6 else unit(np.cross(closing, [0.0, 0.0, 1.0]))


def template_target(env, inst: Inst, rb, tb, sigma_m: float) -> Target:
    """The contact (snapped to the instance's surface), closing line and approach of a template instance, base frame."""
    tpl = inst.template
    rot, pos = _body_pose(env, inst.body)
    origin = pos
    if inst.kind == KNOB_KIND:  # the knob's frame has its origin at the joint's anchor
        joint = scan._joint_above(env.sim.model, inst.body)
        origin = env.sim.data.xanchor[joint].copy()
    p0 = rot @ tpl["p_local"] + origin
    surface = surface_world(env, inst.bodies, TEMPLATE_SURFACE_POINTS)
    p = p0 if surface is None else surface[int(np.argmin(np.linalg.norm(surface - p0, axis=1)))]
    closing = unit(rb.T @ rot @ tpl["closing_local"])
    approach = _orthogonal(unit(rb.T @ rot @ tpl["approach_local"]), closing)
    return Target(inst.inst_id, inst.kind, rb.T @ (p - tb), closing, approach, sigma_m, "template")


@dataclass
class NamedTruth:
    """What the demonstration says about its own target, in the target's frame (frame-independent)."""

    body: int
    kind: str
    role: str
    contact_t: np.ndarray
    closing_t: np.ndarray
    approach_t: np.ndarray
    hold_width: float
    snapped: bool


def named_truth(env, episode: dict, event: dict, task: str, surface_points: int) -> NamedTruth:
    m = env.sim.model
    is_part = event["kind"] == "part"
    if is_part:
        body, kind = m.body_name2id(event["part"]), KIND_OF_TASK[task]
    else:
        body, kind = m.body_name2id(env.objects[event["object"]].root_body), f"object:{event['category']}"
    fr = Frames(env, episode, event, body)
    surface = surface_in_frame(env, _subtree_bodies(m, body), body, surface_points)
    want = fr.points_t if is_part else fr.centre_t
    snapped = surface is not None
    contact = surface[int(np.argmin(np.linalg.norm(surface - want, axis=1)))] if snapped else want
    return NamedTruth(
        body, kind, "part" if is_part else "object", contact, fr.closing_t, fr.approach_t, fr.hold_width, snapped
    )


def _record(env, t: Target, inst: Inst, named: bool, width: float, hold: float, motion) -> Record:
    m = env.sim.model
    part = Part(
        inst.name,
        t.kind,
        m.body_id2name(int(m.body_parentid[inst.body])),
        "oracle",
        1.0,
        _model_name(m, inst.bodies) if inst.role == "part" else "",
    )
    grasp = Grasp(
        "g0",
        "demonstration" if named else "template",
        t.point.tolist(),
        t.approach.tolist(),
        t.closing.tolist(),
        width,
        hold,
    )
    return Record(part, [grasp], motion, selected="g0", frame="base")


def label_frame(
    env, episode: dict, event: dict, task: str, cfg: dict, meta: dict, insts, nt: NamedTruth, step: int, fr: dict
):
    """One labelled frame (views, rgb, the demonstrated record, all targets) at `step` of the demonstration."""
    rc.set_state(env, episode["states"][step])
    rb, tb = base_pose(env)
    cams = [camera_in_base(env, c, cfg["image_size"]) for c in cfg["cameras"]]
    labelled = [i for i in insts if i.kind]
    other_ids = {i.inst_id for i in insts} - {i.inst_id for i in labelled}
    unlabelled = [i for i in insts if i.inst_id in other_ids]
    ignore = np.unique(np.concatenate([i.geoms for i in unlabelled])) if unlabelled else np.zeros(0, int)
    rend = render_ids(env, cams, {i.inst_id: i.geoms for i in labelled}, ignore, cfg["image_size"])
    pixels = {i.inst_id: [int((r["inst"] == i.inst_id).sum()) for r in rend] for i in labelled}
    keep = [i for i in labelled if i.inst_id == 1 or max(pixels[i.inst_id]) >= cfg.get("min_pixels", 16)]
    for i in labelled:
        if i not in keep:  # could be labelled but too small to be: unknown, not negative
            for r in rend:
                r["inst"][r["inst"] == i.inst_id] = IGNORE
    rot_f, pos_f = _body_pose(env, nt.body)
    p_named = rot_f @ nt.contact_t + pos_f
    targets: list[Target] = []
    for i in keep:
        if i.inst_id == 1:
            targets.append(
                Target(
                    1,
                    nt.kind,
                    rb.T @ (p_named - tb),
                    unit(rb.T @ rot_f @ nt.closing_t),
                    unit(rb.T @ rot_f @ nt.approach_t),
                    cfg["sigma_m"],
                    "demo",
                )
            )
        else:
            targets.append(template_target(env, i, rb, tb, cfg["sigma_m"]))
    views = [
        paint_view(c, r["depth"], r["inst"], targets, True, cfg.get("label_mode", "ray"), bool(cfg.get("cdepth")), True)
        for c, r in zip(cams, rend)
    ]
    by_id = {i.inst_id: i for i in insts}
    gap = tip_gap(env)
    frame_meta = {
        **meta,
        "frame": fr["name"],
        "frame_rule": fr["rule"],
        "frame_step": int(step),
        "event_step": int(event["step"]),
        "gripper_dist_m": gripper_distance(env, nt.body, nt.contact_t),
        "units": "m",
        "frame_rule_base": f"base = body {BASE_BODY} at the frame step; cameras are rigid on it",
        "surface_snapped": nt.snapped,
        "kind": nt.kind,
        "task": task,
        "n_targets": len(targets),
    }
    target_rows, named_record = [], None
    for t in targets:  # the demonstrated one is first
        inst = by_id[t.inst]
        named = t.inst == 1
        vis = _visibility(cams, rend, t.point, t.inst)
        motion = _motion(env, event, rb, tb) if named and nt.role == "part" else None
        record = _record(env, t, inst, named, gap if named else 0.0, nt.hold_width if named else 0.0, motion)
        named_record = record if named else named_record
        target_rows.append(
            {
                "inst": t.inst,
                "kind": t.kind,
                "source": t.source,
                "named": named,
                "body": inst.name,
                "record": record.to_dict(),
                "target_pixels": pixels[t.inst],
                **{k: vis[k] for k in ("contact_visible", "contact_depth_gap_m", "contact_on_target")},
            }
        )
    first = target_rows[0]
    named_record.meta = frame_meta | {
        k: first[k] for k in ("target_pixels", "contact_visible", "contact_depth_gap_m", "contact_on_target")
    }
    return {
        "views": views,
        "rgb": [r["rgb"] for r in rend],
        "record": named_record,
        "targets": target_rows,
        "info": frame_meta | {"contact_visible": first["contact_visible"]},
        "frame": fr["name"],
    }


def build_frames(env, episode: dict, event: dict, task: str, cfg: dict, meta: dict, templates: dict) -> list[dict]:
    """The labelled frames of one demonstration, one per entry of `cfg["frames"]`."""
    nt = named_truth(env, episode, event, task, cfg.get("surface_points", 3000))
    insts = enumerate_insts(env, episode, templates, nt.body, nt.kind, nt.role)
    out = []
    for fr in cfg["frames"]:
        if fr["rule"] == "far":
            step, dist, rule = far_step(env, episode, event, nt.body, nt.contact_t, fr["min_dist_m"])
            fr = {**fr, "rule": rule, "distance_m": dist}
        else:
            step = max(0, int(event["step"]) - int(fr["lead_steps"]))
        out.append(label_frame(env, episode, event, task, cfg, meta, insts, nt, step, fr))
    return out


def save_frame(sample: dict, out_dir) -> None:
    """views (npz), rgb (png), the demonstrated record (truth.json) and every target (targets.json) of one frame."""
    import json
    from pathlib import Path

    import cv2

    from affordance_vla.affordance import io as aio

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for v, rgb in zip(sample["views"], sample["rgb"]):
        aio.save_view(v, out / f"view_{v.camera.name}.npz")
        cv2.imwrite(str(out / f"rgb_{v.camera.name}.png"), rgb[..., ::-1])
    rec.save(sample["record"], out / "truth.json")
    (out / "targets.json").write_text(
        json.dumps({"frame": sample["info"], "targets": sample["targets"]}, default=float)
    )
