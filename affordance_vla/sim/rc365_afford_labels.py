"""RoboCasa365 adapter of the affordance module (AFFO-52, S1-1): dense map labels and the true record from truth.

Outside `affordance_vla/affordance/` on purpose: the module does not know RoboCasa. This file replays one recorded
demonstration to its grasp, reads the truth there (contact point, closing line, approach, joint) from the simulator and
from the demonstration's recorded gripper pose, goes back to a frame shortly BEFORE the contact (the map must say where
to act before the hand is there), renders the two third-person cameras (RGB, depth, geom ids) and paints the labels.

Truth at the grasp (events of `rc365_scan`, extraction runs `extract_v1` / `extract_objects_v1`):
- part (drawer / door handle, stove knob, faucet handle): p = the point of the part's visual surface nearest to the mean
  of the finger contact points (the fingers touch collision geoms, a few mm off the mesh the camera sees);
- object: p = the point of the object's visual surface nearest to the gripper centre (a mug's handle is grasped with the
  fingers around it, the centre of the grasp is in the air; the map can only mark a surface);
- closing line = the gripper's x axis, approach = its z axis, both taken in the part's (object's) frame at the grasp and
  moved with the part to the label frame; width = fingertip distance at the label frame (opening) and at the grasp.
All in the robot base frame (`mobilebase0_base`) of the label frame. Needs the robocasa365 env.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from affordance_vla.affordance import io as aio
from affordance_vla.affordance import record as rec
from affordance_vla.affordance.labels import Target, paint_view
from affordance_vla.affordance.lift import project
from affordance_vla.affordance.record import Grasp, Motion, Part, Record, unit
from affordance_vla.affordance.schema import BACKGROUND, IGNORE, Camera
from affordance_vla.sim import rc365_scan as scan
from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.object_surface import body_meshes

BASE_BODY = "mobilebase0_base"
TIPS = scan.TIPS
FAR_M = 20.0  # depth beyond this is the far plane (outside the windows): no geometry
KIND_OF_TASK = {
    "OpenDrawer": "drawer_handle",
    "OpenCabinet": "door_handle",
    "TurnOffStove": "knob",
    "TurnOnSinkFaucet": "faucet_handle",
}
DEPTH_TOLERANCE_M = 0.02  # a point is visible in a view if the depth image at its pixel is this close to its depth


def base_pose(env) -> tuple[np.ndarray, np.ndarray]:
    m, d = env.sim.model, env.sim.data
    b = m.body_name2id(BASE_BODY)
    return d.xmat[b].reshape(3, 3).copy(), d.xpos[b].copy()


def camera_in_base(env, name: str, size: int) -> Camera:
    """The simulator camera as an OpenCV pinhole camera (x right, y down, z forward) in the robot base frame."""
    m, d = env.sim.model, env.sim.data
    cam = m.camera_name2id(name)
    r_cv = d.cam_xmat[cam].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])  # MuJoCo cameras look along -z, y up
    rb, tb = base_pose(env)
    T = np.eye(4)
    T[:3, :3] = rb.T @ r_cv
    T[:3, 3] = rb.T @ (d.cam_xpos[cam] - tb)
    f = 0.5 * size / np.tan(np.radians(m.cam_fovy[cam]) / 2)
    return Camera(name, np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1.0]]), T, (size, size))


def _body_pose(env, body: int) -> tuple[np.ndarray, np.ndarray]:
    d = env.sim.data
    return d.xmat[body].reshape(3, 3).copy(), d.xpos[body].copy()


def _subtree_bodies(model, root: int) -> np.ndarray:
    """Ids of `root` and every body below it."""
    parent = model.body_parentid
    out = []
    for b in range(model.nbody):
        x = b
        while x != 0 and x != root:
            x = int(parent[x])
        if x == root:
            out.append(b)
    return np.array(out)


def surface_world(env, bodies: np.ndarray, count: int) -> np.ndarray | None:
    """`count` points per body on the visual meshes of `bodies` (current state), in the world frame (seeded: the same
    points every time); None if no body has a mesh."""
    m = env.sim.model
    chunks = []
    for b in bodies:
        try:
            verts, faces = body_meshes(m, int(b))
        except ValueError:
            continue
        r_b, t_b = _body_pose(env, int(b))
        tri = (verts @ r_b.T + t_b)[faces]
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        rng = np.random.default_rng(0)
        pick = rng.choice(len(tri), size=count, p=area / area.sum())
        u, v = rng.random((2, count))
        out = u + v > 1
        u, v = np.where(out, 1 - u, u), np.where(out, 1 - v, v)
        chunks.append(
            tri[pick][:, 0]
            + u[:, None] * (tri[pick][:, 1] - tri[pick][:, 0])
            + v[:, None] * (tri[pick][:, 2] - tri[pick][:, 0])
        )
    return np.concatenate(chunks) if chunks else None


def surface_in_frame(env, bodies: np.ndarray, frame_body: int, count: int) -> np.ndarray | None:
    """Points on the visual meshes of `bodies` (current state) in the frame of `frame_body`; None if none has one."""
    rot, pos = _body_pose(env, frame_body)
    pts = surface_world(env, bodies, count)
    return None if pts is None else (pts - pos) @ rot


def tip_gap(env) -> float:
    m, d = env.sim.model, env.sim.data
    a, b = (d.xpos[m.body_name2id(t)] for t in TIPS)
    return float(np.linalg.norm(a - b))


class Frames:
    """Truth read at the grasp step: the gripper's closing line and approach in the target's frame."""

    def __init__(self, env, episode: dict, event: dict, target_body: int):
        rc.set_state(env, episode["states"][event["step"]])
        rot_e, pos_e = _body_pose(env, target_body)
        ee = np.asarray(event["ee_rot"]).reshape(3, 3)
        self.closing_t = unit(rot_e.T @ ee[:, 0])  # in the target's frame
        self.approach_t = unit(rot_e.T @ ee[:, 2])
        self.hold_width = tip_gap(env)
        self.centre_t = rot_e.T @ (np.asarray(event["grasp_centre"]) - pos_e)
        pts = event.get("points")
        self.points_t = rot_e.T @ (np.mean(pts, axis=0) - pos_e) if pts else self.centre_t


def _model_name(model, bodies: np.ndarray) -> str:
    """The visual mesh name of a part (the asset, e.g. a handle model), or ''."""
    for g in range(model.ngeom):
        if model.geom_bodyid[g] in bodies and model.geom_type[g] == 7:
            return model.mesh(int(model.geom_dataid[g])).name
    return ""


def ignore_geoms(env, target_bodies: np.ndarray) -> np.ndarray:
    """Geoms of things that may be interactable but have no label here: every scene object and every handle / knob body
    that is not the target. They are IGNORE in the maps (neither positive nor negative)."""
    m = env.sim.model
    bodies: set[int] = set()
    for obj in env.objects.values():
        bodies |= set(_subtree_bodies(m, m.body_name2id(obj.root_body)).tolist())
    for b in range(m.nbody):
        name = m.body_id2name(b) or ""
        if scan.PART_BODY.search(name) and not name.startswith(("robot0", scan.GRIPPER)):
            bodies |= set(_subtree_bodies(m, b).tolist())
    bodies -= set(target_bodies.tolist())
    return np.flatnonzero(np.isin(m.geom_bodyid, list(bodies)))


def render_instance_views(env, cams, target_geoms, other_geoms, size: int) -> list[dict]:
    """Per camera: rgb, depth (0 where there is no geometry) and the id image (1 target, IGNORE, BACKGROUND)."""
    out = []
    for cam in cams:
        v = rc.render_view(env, cam.name, size, depth=True, seg=True)
        depth = np.where((v["geom"] >= 0) & (v["depth"] < FAR_M), v["depth"], 0.0).astype(np.float32)
        inst = np.full((size, size), BACKGROUND, np.int32)
        inst[np.isin(v["geom"], other_geoms)] = IGNORE
        inst[np.isin(v["geom"], target_geoms)] = 1
        out.append({"rgb": v["rgb"], "depth": depth, "inst": inst})
    return out


def build_sample(env, episode: dict, event: dict, task: str, cfg: dict, meta: dict) -> dict:
    """Everything one sample needs: pixel-resolution ViewMaps with 3D layers, RGB images and the true record.

    `cfg`: image_size, cameras, lead_steps, sigma_m, surface_points. Returns {"views", "rgb", "record", "info"}."""
    m = env.sim.model
    is_part = event["kind"] == "part"
    if is_part:
        target_body, kind = m.body_name2id(event["part"]), KIND_OF_TASK[task]
    else:
        target_body, kind = m.body_name2id(env.objects[event["object"]].root_body), f"object:{event['category']}"
    fr = Frames(env, episode, event, target_body)
    # p is a point of the visual surface (the fingers touch collision geoms, which differ from the mesh by a few mm)
    surface = surface_in_frame(env, _subtree_bodies(m, target_body), target_body, cfg.get("surface_points", 3000))
    want = fr.points_t if is_part else fr.centre_t
    snapped = surface is not None
    contact_t = surface[int(np.argmin(np.linalg.norm(surface - want, axis=1)))] if snapped else want
    step = max(0, event["step"] - cfg["lead_steps"])
    rc.set_state(env, episode["states"][step])
    rb, tb = base_pose(env)
    rot_f, pos_f = _body_pose(env, target_body)
    p = rb.T @ (rot_f @ contact_t + pos_f - tb)
    closing, approach = unit(rb.T @ rot_f @ fr.closing_t), unit(rb.T @ rot_f @ fr.approach_t)
    bodies = _subtree_bodies(m, target_body)
    target_geoms = np.flatnonzero(np.isin(m.geom_bodyid, bodies))
    cams = [camera_in_base(env, c, cfg["image_size"]) for c in cfg["cameras"]]
    rend = render_instance_views(env, cams, target_geoms, ignore_geoms(env, bodies), cfg["image_size"])
    target = Target(1, kind, p, closing, approach, cfg["sigma_m"])
    views = [
        paint_view(c, r["depth"], r["inst"], [target], with_3d=True, mode=cfg.get("label_mode", "ray"))
        for c, r in zip(cams, rend)
    ]
    part = Part(
        m.body_id2name(target_body),
        kind,
        m.body_id2name(int(m.body_parentid[target_body])),
        "oracle",
        1.0,
        _model_name(m, bodies),
    )
    grasp = Grasp("g0", "demonstration", p.tolist(), approach.tolist(), closing.tolist(), tip_gap(env), fr.hold_width)
    info = _visibility(cams, rend, p) | {
        "surface_snapped": snapped,
        "label_step": int(step),
        "event_step": int(event["step"]),
        "kind": kind,
        "task": task,
        "units": "m",
        "frame_rule": f"base = body {BASE_BODY} at the label frame; cameras are rigid on it",
        "lead_steps": int(cfg["lead_steps"]),
    }
    record = Record(
        part,
        [grasp],
        _motion(env, event, rb, tb) if is_part else None,
        selected="g0",
        meta={**meta, **info},
        frame="base",
    )
    return {"views": views, "rgb": [r["rgb"] for r in rend], "record": record, "info": info}


def _motion(env, event: dict, rb, tb) -> Motion | None:
    """The joint above the part at the label frame, in the base frame; open_sign from the demonstration's own motion."""
    m, d = env.sim.model, env.sim.data
    if not event.get("joint"):
        return None
    joint = m.joint_name2id(event["joint"])
    sign = float(np.sign(event["q_end"] - event["q_start"])) or 1.0
    return Motion(
        "slide" if m.jnt_type[joint] == scan.SLIDE else "hinge",
        event["joint"],
        unit(rb.T @ d.xaxis[joint]).tolist(),
        (rb.T @ (d.xanchor[joint] - tb)).tolist(),
        sign,
        float(d.qpos[m.jnt_qposadr[joint]]),
        float(event["q_end"]),
        [float(x) for x in m.jnt_range[joint]],
    )


def _visibility(cams, rend, p: np.ndarray, inst_id: int = 1) -> dict:
    """Per view: pixels of the target; whether the contact point is seen (depth at its pixel matches its depth);
    whether its projection falls inside the target's silhouette (then two views can triangulate it even if it is on
    the far side)."""
    info: dict = {"target_pixels": [], "contact_visible": [], "contact_depth_gap_m": [], "contact_on_target": []}
    for cam, r in zip(cams, rend):
        info["target_pixels"].append(int((r["inst"] == inst_id).sum()))
        uv, z = project(cam, p)
        ok = bool(np.isfinite(uv).all() and z[0] > 0 and 0 <= uv[0, 0] < cam.size[1] and 0 <= uv[0, 1] < cam.size[0])
        seen = float(r["depth"][int(uv[0, 1]), int(uv[0, 0])]) if ok else 0.0
        gap = abs(seen - float(z[0])) if ok and seen > 0 else None
        info["contact_depth_gap_m"].append(gap)
        info["contact_on_target"].append(bool(ok and r["inst"][int(uv[0, 1]), int(uv[0, 0])] == inst_id))
        info["contact_visible"].append(bool(gap is not None and gap <= DEPTH_TOLERANCE_M))
    return info


def save_sample(sample: dict, out: Path) -> None:
    """views (npz), rgb (png) and the true record (json) of one sample under `out`."""
    import cv2

    out.mkdir(parents=True, exist_ok=True)
    for v, rgb in zip(sample["views"], sample["rgb"]):
        aio.save_view(v, out / f"view_{v.camera.name}.npz")
        cv2.imwrite(str(out / f"rgb_{v.camera.name}.png"), rgb[..., ::-1])
    rec.save(sample["record"], out / "truth.json")
