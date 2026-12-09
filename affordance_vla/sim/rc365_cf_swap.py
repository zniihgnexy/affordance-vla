"""Category-level paired counterfactuals, type (a): the same scene with another instance of the same category
(AFFO-63, S4-1, round 2; CPU).

Per source demonstration (human, pretrain scene) another instance replaces the demonstrated one and the gripper path is
retargeted to the grasp the category label asks for on it (`affordance_vla.affordance.category_swap`), then executed
closed loop with `rc365_cf.execute`; success is the environment's own `_check_success()`.

- mug: the model of the manipulated mug is replaced (`object_cfgs[..].info.mjcf_path` of the episode meta data) and the
  simulator state of the demonstration is set again with the mug placed on the same counter spot (same lowest point and
  horizontal centroid, turned about the vertical): `handle_aligned` turns it so that its handle is where the source
  mug's handle was, `as_placed` keeps the source mug's yaw (the handle ends up where it happens to be);
- drawer: the cabinet style's handle model is replaced (the S4-0 `swap_handle` of `rc365_variants`, read only); the
  state of the demonstration is unchanged (a handle has no joint).

Only instances of the PRETRAIN split are used (never the target split, the S4-0 test shapes or the held-out handles):
`pretrain_mugs`, `pretrain_handles`.
"""

from __future__ import annotations

import copy
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, replace

import numpy as np
from scipy.spatial.transform import Rotation

from affordance_vla.affordance import category as cat
from affordance_vla.affordance import category_swap as sw
from affordance_vla.sim import rc365_category_data as data
from affordance_vla.sim import rc365_cf as sim
from affordance_vla.sim import rc365_cf_sample as cs
from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.rc365_episodes import instance_key

ALIGN = ("handle_aligned", "as_placed")
REGISTRY = "objaverse"
HANDLE = re.compile(r"CabinetHandle\d+")


@dataclass
class Swapped:
    new: cs.NewGrasp  # `pose`: the grasp in the new instance's frame; side / source_side for the instruction
    src: cs.Source  # the source with the episode of the new scene and the new instance's body id
    targets: np.ndarray
    instance: str
    info: dict


def pretrain_mugs() -> dict[str, str]:
    """{instance key: model.xml path} of the mugs of the pretrain split (RoboCasa's own rule) of the `objaverse`
    registry, the one the demonstrated scenes sample from (the env refuses a model of another registry)."""
    return {instance_key(p): str(p) for p in rc.category_instances("mug")[REGISTRY]["pretrain"]}


def handle_model_of(xml: str, part: str) -> str | None:
    """The `CabinetHandleNNN` model of the visual meshes under body `part` of a scene's xml."""
    for body in ET.fromstring(xml).iter("body"):
        if body.get("name") == part:
            for geom in body.iter("geom"):
                found = HANDLE.search(geom.get("mesh") or "")
                if found:
                    return found.group(0)
    return None


def world_label(pose: np.ndarray, body_label: dict) -> dict:
    """A body-frame label (centre, closing, approach) in the world for the body at `pose`."""
    r = pose[:3, :3]
    return {
        "centre": r @ np.asarray(body_label["centre"], float) + pose[:3, 3],
        "closing": r @ np.asarray(body_label["closing"], float),
        "approach": r @ np.asarray(body_label["approach"], float),
    }


def target_label(t: cat.CategoryTarget) -> dict:
    return {"centre": t.centre, "closing": t.closing, "approach": t.approach}


BASE_JOINTS = ("mobilebase0_joint_mobile_forward", "mobilebase0_joint_mobile_side", "mobilebase0_joint_mobile_yaw")


def snapshot(env) -> dict:
    """Joint values by name of the live scene and the world pose of the robot base (what a rebuilt scene needs)."""
    m, d = env.sim.model, env.sim.data
    q = {}
    for j in range(m.njnt):
        adr = int(m.jnt_qposadr[j])
        size = 7 if m.jnt_type[j] == 0 else (4 if m.jnt_type[j] == 1 else 1)
        q[m.joint_id2name(j)] = d.qpos[adr : adr + size].copy()
    base = m.body_name2id("mobilebase0_base")
    return {"q": q, "base_pos": d.xpos[base].copy(), "base_yaw": sw.yaw_of(d.xmat[base].reshape(3, 3))}


def restore(env, snap: dict) -> None:
    """Set the live scene to a snapshot of another build of the same scene. The joint values are copied by name;
    the base joints are solved for the snapshot's world pose (the builds put the robot's anchor frame differently)."""
    m, d = env.sim.model, env.sim.data
    ids = {m.joint_id2name(j): j for j in range(m.njnt)}
    for name, value in snap["q"].items():
        if name in ids and name not in BASE_JOINTS and len(value) == (7 if m.jnt_type[ids[name]] == 0 else 1):
            adr = int(m.jnt_qposadr[ids[name]])
            d.qpos[adr : adr + len(value)] = value
    d.qvel[:] = 0.0
    for name in BASE_JOINTS:
        d.qpos[int(m.jnt_qposadr[ids[name]])] = 0.0
    env.sim.forward()
    base = m.body_name2id("mobilebase0_base")
    axes = np.stack([d.xaxis[ids[n]][:2] for n in BASE_JOINTS[:2]], axis=1)  # world axes of forward and side
    q_move = np.linalg.solve(axes, snap["base_pos"][:2] - d.xpos[base][:2])
    yaw0 = sw.yaw_of(d.xmat[base].reshape(3, 3))
    for name, value in zip(BASE_JOINTS, (*q_move, sw.wrap(snap["base_yaw"] - yaw0))):
        d.qpos[int(m.jnt_qposadr[ids[name]])] = value
    env.sim.forward()
    if hasattr(env, "update_state"):
        env.update_state()


def _install(env, snap: dict, ep_meta: dict) -> bool:
    """Build the scene of `ep_meta` and put it in the state of the snapshot (False if the joints do not match)."""
    if hasattr(env, "set_attrs_from_ep_meta"):  # the same two entry points as `rc.reset_to_episode`
        env.set_attrs_from_ep_meta(ep_meta)
    else:
        env.set_ep_meta(ep_meta)
    env.reset()
    names = {env.sim.model.joint_id2name(j) for j in range(env.sim.model.njnt)}
    if not set(snap["q"]) <= names:
        return False
    restore(env, snap)
    return True


def _episode_of(env, src: cs.Source, ep_meta: dict) -> dict:
    meta = {**src.episode["ep_meta"], "object_cfgs": copy.deepcopy(env.get_ep_meta()["object_cfgs"])}
    return {
        "states": np.asarray([env.sim.get_state().flatten()]),
        "actions": src.episode["actions"],
        "model": env.sim.model.get_xml(),
        "ep_meta": meta,
    }


def set_free_body(env, root: str, rot: np.ndarray, pos: np.ndarray) -> None:
    m, d = env.sim.model, env.sim.data
    body = m.body_name2id(root)
    joint = int(m.body_jntadr[body])
    adr, dof = int(m.jnt_qposadr[joint]), int(m.jnt_dofadr[joint])
    x, y, z, w = Rotation.from_matrix(rot).as_quat()
    d.qpos[adr : adr + 3] = pos
    d.qpos[adr + 3 : adr + 7] = (w, x, y, z)
    d.qvel[dof : dof + 6] = 0.0
    env.sim.forward()


def _source_label(src: cs.Source, labels: dict) -> dict:
    body = {k: labels[f"body_{k}"] for k in ("centre", "closing", "approach")}
    return world_label(src.obj[src.close], body)


def build_mug(env, src: cs.Source, model, labels: dict, y_path: str, align: str) -> Swapped | None:
    """The scene of the source demonstration with the mug replaced by the model at `y_path`."""
    name = src.event["object"]
    meta = copy.deepcopy(src.episode["ep_meta"])
    cfg = next((c for c in meta["object_cfgs"] if c["name"] == name), None)
    if cfg is None:
        return None
    rc.reset_to_episode(env, src.episode)
    snap = snapshot(env)
    g_x = data.object_geometry(env, name)
    pts_x = g_x.surface.points @ g_x.rot.T + g_x.pos
    centroid, bottom, yaw = pts_x[:, :2].mean(0), float(pts_x[:, 2].min()), sw.yaw_of(g_x.rot)
    rc.set_state(env, src.episode["states"][src.close])
    base_close = data.base_pose(env)
    side_src = sw.side_of(base_close[0].T @ (src.eef[src.close][:3, 3] - np.append(pts_x[:, :2].mean(0), 0.0)))
    cfg["info"] = {**cfg["info"], "mjcf_path": y_path}
    if not _install(env, snap, meta):
        return None
    root = env.objects[name].root_body
    surface = data.object_geometry(env, name).surface
    label_x = _source_label(src, labels)

    def place(turn: float):
        rot, pos = sw.place_on_floor(surface.points, yaw + turn, centroid, bottom)
        set_free_body(env, root, rot, pos)
        g = data.object_geometry(env, name)
        robot = g.rot.T @ (base_close[1] - g.pos)
        return g, model.target(g, robot=robot)

    g_y, t_y = place(0.0)
    if align == "handle_aligned":
        pts_y = g_y.surface.points @ g_y.rot.T + g_y.pos
        c_y = pts_y[:, :2].mean(0)
        h_x = label_x["centre"][:2] - centroid
        h_y = (g_y.rot @ t_y.centre + g_y.pos)[:2] - c_y
        g_y, t_y = place(sw.wrap(sw.horizontal_angle(h_x) - sw.horizontal_angle(h_y)))
    pose_y = sim.body_pose(env, env.sim.model.body_name2id(root))
    label_y = world_label(pose_y, target_label(t_y))
    grasp_world = sw.carried_grasp(src.eef[src.close], label_x, label_y)
    targets, grasp_obj = sw.retarget_swap(src.eef, src.obj, src.close, pose_y, grasp_world, src.release)
    pts_new = g_y.surface.points @ g_y.rot.T + g_y.pos
    side = sw.side_of(base_close[0].T @ (grasp_world[:3, 3] - np.append(pts_new[:, :2].mean(0), 0.0)))
    episode = _episode_of(env, src, meta)
    new = cs.NewGrasp(grasp_obj, side, side_src, {"instance": instance_key(y_path), "align": align})
    info = _info(label_x, label_y, grasp_world, src.eef[src.close])
    return Swapped(
        new, replace(src, episode=episode, body=env.sim.model.body_name2id(root)), targets, instance_key(y_path), info
    )


def _info(label_x: dict, label_y: dict, grasp_new: np.ndarray, grasp_src: np.ndarray) -> dict:
    return {
        "label_move_cm": 100 * float(np.linalg.norm(label_y["centre"] - label_x["centre"])),
        "grasp_turn_deg": float(
            np.degrees(np.linalg.norm(Rotation.from_matrix(grasp_new[:3, :3] @ grasp_src[:3, :3].T).as_rotvec()))
        ),
    }


def build_handle(env, src: cs.Source, model, labels: dict, handle: str) -> Swapped | None:
    """The scene of the source demonstration with the cabinet handle model replaced by `handle`."""
    from affordance_vla.sim import rc365_variants as var

    meta = copy.deepcopy(src.episode["ep_meta"])
    rc.reset_to_episode(env, src.episode)
    snap = snapshot(env)
    rc.set_state(env, src.episode["states"][src.close])
    g_x = data.part_geometry(env, src.body)
    pts_x = g_x.surface.points
    axis_x = cs.handle_axis(pts_x)
    s_x = float((src.grasp[:3, 3]) @ axis_x)
    side_src = sw.handle_end(g_x.base_rot.T @ g_x.rot @ axis_x, s_x, *_range(pts_x, axis_x))
    part = env.sim.model.body_id2name(src.body)
    var._patch_style_loading()
    var.STATE.variant = var.Variant("swap", "D", "OpenDrawer", None, handles=(handle,))
    var.STATE.seed = 0
    try:
        ok = _install(env, snap, meta)
    finally:
        var.STATE.variant = None
    if not ok:
        return None
    body = env.sim.model.body_name2id(part)
    g_y = data.part_geometry(env, body)
    t_y = model.target(g_y)
    pose_y = sim.body_pose(env, body)
    label_x = _source_label(src, labels)
    label_y = world_label(pose_y, target_label(t_y))
    grasp_world = sw.carried_grasp(src.eef[src.close], label_x, label_y)
    targets, grasp_obj = sw.retarget_swap(src.eef, src.obj, src.close, pose_y, grasp_world, src.release)
    axis_y = cs.handle_axis(g_y.surface.points)
    s_y = float(grasp_obj[:3, 3] @ axis_y)
    side = sw.handle_end(g_y.base_rot.T @ g_y.rot @ axis_y, s_y, *_range(g_y.surface.points, axis_y))
    new = cs.NewGrasp(
        grasp_obj, side, side_src, {"instance": handle, "handle_range_m": list(_range(g_y.surface.points, axis_y))}
    )
    return Swapped(
        new,
        replace(src, episode=_episode_of(env, src, meta), body=body),
        targets,
        handle,
        _info(label_x, label_y, grasp_world, src.eef[src.close]),
    )


def _range(points: np.ndarray, axis: np.ndarray) -> tuple[float, float]:
    proj = points @ axis
    return float(proj.min()), float(proj.max())
