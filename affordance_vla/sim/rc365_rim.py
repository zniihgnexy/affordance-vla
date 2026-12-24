"""Rim grasps of mugs of other shapes in the RoboCasa365 simulator (AFFO-81; CPU, software rendering).

A pretrain demonstration supplies the kitchen, the robot's base and torso motion and the gripper timing
(`rc365_cf_sample.Source`). Its mug
is put back on the same counter spot with the same model, stretched by `scale` (x, y, z of its own frame,
`object_scale` of the object
config), turned by `yaw_offset`. The category rim template (`affordance.mug_rim`) is carried to that mug and gives
the grasp; the arm
follows a scripted path to it (above the rim, down onto the wall, then the demonstration's own lift and carry with
the mug riding in the
hand). The scripted path replaces only the arm before the first closing command; base, torso and gripper commands
are the demonstration's.

Outcome of an attempt (`classify`): the mug must leave the table (`lift_min_m`) and still be in the hand at the step
the demonstration
opens the gripper; otherwise the reason is the first of `arrival` (the hand did not reach the grasp pose), `knocked`
(the mug moved
before the gripper closed), `not_lifted` (never rose `slip_lift_m`), `slipped` (rose, then was not in the hand at
the release).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np

from affordance_vla.affordance import category_cf as cf
from affordance_vla.affordance import category_swap as sw
from affordance_vla.affordance import mug_rim as rim
from affordance_vla.plan.category_frame import fit_frame
from affordance_vla.sim import rc365_category_data as data
from affordance_vla.sim import rc365_cf as sim
from affordance_vla.sim import rc365_cf_swap as swap
from affordance_vla.sim import rc365_cf_xml as xmlt
from affordance_vla.sim import robocasa365 as rc

FINGER_TIPS = ("gripper0_right_finger_joint1_tip", "gripper0_right_finger_joint2_tip")
CENTRE_IN_SITE = np.array(
    [-0.00025, 0.0, 0.0114]
)  # grasp centre (middle of the fingertips) in the gripper site's frame (measured on a demonstration)


@dataclass
class Scene:
    episode: dict  # the source demonstration's actions, the live state, the patched scene file
    body: int
    pose: np.ndarray  # (4, 4) world pose of the mug at the start
    surface: object  # Surface in the body frame
    up: np.ndarray  # body-frame up
    name: str


def build_scene(env, src, scale: tuple[float, float, float], yaw_offset: float = 0.0) -> Scene:
    """The demonstration's scene with its mug replaced by the same model stretched by `scale`, on the same counter
    spot (same lowest
    point and horizontal centroid), turned by `yaw_offset` about the vertical."""
    name = src.event["object"]
    meta = copy.deepcopy(src.episode["ep_meta"])
    cfg = next(c for c in meta["object_cfgs"] if c["name"] == name)
    rc.reset_to_episode(env, src.episode)
    g_x = data.object_geometry(env, name)
    pts_x = g_x.surface.points @ g_x.rot.T + g_x.pos
    centroid, bottom, yaw = pts_x[:, :2].mean(0), float(pts_x[:, 2].min()), sw.yaw_of(g_x.rot)
    cfg["object_scale"] = [float(s) for s in scale]
    root = env.objects[name].root_body
    xml = xmlt.transplant(src.episode["model"], swap.scene_xml(env, meta), [root])
    rc.reset_to_episode(env, swap._scene_of(src, meta, xml))
    root = env.objects[name].root_body
    geom = data.object_geometry(env, name)
    rot, pos = sw.place_on_floor(geom.surface.points, yaw + yaw_offset, centroid, bottom)
    swap.set_free_body(env, root, rot, pos)
    body = env.sim.model.body_name2id(root)
    return Scene(swap._episode_of(env, src, xml), body, sim.body_pose(env, body), geom.surface, geom.up, name)


def rim_grasp_world(scene: Scene, depth_m: float = rim.DEPTH_M) -> tuple[np.ndarray, dict]:
    """(world pose of the gripper site for the rim grasp, the grasp dict in the mug's body frame)."""
    frame = fit_frame(scene.surface.points, scene.up)
    g = rim.rim_grasp(scene.surface.points, frame, scene.up, depth_m=depth_m)
    r = scene.pose[:3, :3]
    rot = rim.gripper_frame(r @ g["closing"], r @ g["approach"])
    centre = r @ g["centre"] + scene.pose[:3, 3]
    return cf.make_pose(rot, centre - rot @ CENTRE_IN_SITE), g


def rim_targets(src, scene: Scene, grasp: np.ndarray, p: dict) -> np.ndarray:
    """(T, 4, 4) gripper targets: the demonstration's path, then above the rim, down onto the wall by the closing
    step, then the demonstrated
    carry with the mug in the hand. `p`: pre_height_m, blend_start, blend_len, descend_len (steps before the closing
    step)."""
    grasp_obj = cf.inv(scene.pose) @ grasp
    obj_new = sw.moving_object(src.obj, src.close, scene.pose)
    out = cf.retarget(src.eef, obj_new, src.close, grasp_obj, release=src.release)
    above = grasp.copy()
    # the pre-grasp point: straight above the grasp (the rim, approach down), or with `standoff: approach` straight back
    # along the hand's own approach axis (a handle grasp from the side; AFFO-90, S7-2)
    back = -grasp[:3, 2] if p.get("standoff", "up") == "approach" else np.array([0.0, 0.0, 1.0])
    above[:3, 3] += p["pre_height_m"] * back
    t_a = max(src.close - int(p["blend_start"]), 0)
    t_b, t_c = t_a + int(p["blend_len"]), src.close - int(p["descend_len"])
    for t in range(t_a, src.close + 1):
        if t < t_b:
            out[t] = cf.blend_poses(src.eef[t_a], above, cf.smoothstep((t - t_a) / max(t_b - t_a, 1)))
        elif t < t_c:
            out[t] = above
        else:
            out[t] = cf.blend_poses(above, grasp, (t - t_c) / max(src.close - t_c, 1))
    return out


def tip_positions(env) -> np.ndarray:
    m, d = env.sim.model, env.sim.data
    return np.stack([d.xpos[m.body_name2id(n)].copy() for n in FINGER_TIPS])


def tracks(env, states: np.ndarray, body: int, contact_body: np.ndarray) -> dict[str, np.ndarray]:
    """Along the executed states: the mug position (T, 3), its tilt from upright in degrees (T,), the hand centre
    (T, 3) and the grasped
    rim point carried with the mug (T, 3)."""
    out: dict[str, list] = {"mug": [], "tilt": [], "hand": [], "contact": []}
    for s in states:
        rc.set_state(env, s)
        pose, site = sim.body_pose(env, body), sim.site_pose(env)
        out["mug"].append(pose[:3, 3])
        out["tilt"].append(float(np.degrees(np.arccos(np.clip(pose[2, 2], -1, 1)))))
        out["hand"].append(site[:3, :3] @ CENTRE_IN_SITE + site[:3, 3])
        out["contact"].append(pose[:3, :3] @ contact_body + pose[:3, 3])
    return {k: np.asarray(v) for k, v in out.items()}


def classify(roll, tr: dict[str, np.ndarray], close_exec: int, release_exec: int, p: dict) -> dict:
    """Outcome and reason of one attempt from the executed tracks (`tracks`) and the step numbers of the closing
    command and of the
    release, counted in executed steps (a hold shifts them). "In the hand": the grasped rim point is within
    `hold_gap_m` of the hand
    centre at the release step."""
    track, tilt, start = tr["mug"], tr["tilt"], tr["mug"][0]
    rise = track[:, 2] - start[2]
    moved = float(np.linalg.norm(track[: close_exec + 1, :2] - start[:2], axis=1).max())
    tilt_before = float(tilt[: close_exec + 1].max() - tilt[0])
    end = min(release_exec, len(track) - 1)
    gap = float(np.linalg.norm(tr["contact"][end] - tr["hand"][end]))
    held = bool(rise[end] >= p["lift_min_m"] and gap <= p["hold_gap_m"])
    peak = float(rise[close_exec:].max())
    if held:
        reason = "ok"
    elif not roll.hold_converged:
        reason = "arrival"
    elif moved > p["knock_m"] or tilt_before > p["knock_deg"]:
        reason = "knocked"
    elif peak < p["slip_lift_m"]:
        reason = "not_lifted"
    else:
        reason = "slipped"
    return {
        "success": held,
        "reason": reason,
        "mug_moved_before_close_m": moved,
        "mug_tilt_before_close_deg": tilt_before,
        "lift_peak_m": peak,
        "lift_at_release_m": float(rise[end]),
        "rim_to_hand_at_release_m": gap,
    }


def run_attempt(env, src, shape: tuple[float, float, float], yaw_offset: float, p: dict) -> tuple[dict, Scene, object]:
    """One rim grasp of the demonstration's mug stretched by `shape`. Returns (record, scene, rollout)."""
    scene = build_scene(env, src, shape, yaw_offset)
    grasp, body_grasp = rim_grasp_world(scene, p["depth_m"])
    targets = rim_targets(src, scene, grasp, p)
    roll = sim.execute(env, scene.episode, targets, src.close)
    states = np.asarray(roll.states)
    tr = tracks(env, states, scene.body, body_grasp["contact"])
    close_exec = src.close + roll.holds
    release_exec = (src.release if src.release is not None else len(states)) + roll.holds
    out = classify(roll, tr, close_exec, release_exec, p)
    out |= {
        "arrival_err_m_rad": list(roll.arrival_err),
        "holds": roll.holds,
        "hold_converged": roll.hold_converged,
        "task_success": bool(roll.success),
        "close_step": close_exec,
        "release_step": release_exec,
        "grasp_body": {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in body_grasp.items()},
    }
    return out, scene, roll
