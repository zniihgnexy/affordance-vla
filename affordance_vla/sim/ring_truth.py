"""The simulator-truth interaction record of a drawer with a closed-loop bar handle (AFFO-45; CPU).

Reads the saved scene (after `robocasa365.reset_to_episode`): the handle body of the target drawer, the geoms of its
bar and posts, the drawer's joint (axis, range, value), and builds the record (`affordance_vla.memory.record`): the
part, the candidate grasps of `configs/rc365_ring_drawer/candidates.yaml`, the motion and q*, and, with
`sweep_candidates`, the feasibility of every candidate from the interaction sphere swept along the travel.
Source: oracle. The handle and joint lookup follows `rc365_plan_oracle.PlanOracle._find_parts` (bodies of the drawer
fixture whose name says handle, the joint above them, `rc365_scan._joint_above`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from affordance_vla.memory.record import Feasibility, Motion, Part, Record
from affordance_vla.sim import rc365_scan as scan
from affordance_vla.sim import ring_candidates as rcand
from affordance_vla.sim import ring_handle as rh
from affordance_vla.sim import ring_sweep as rsw
from affordance_vla.sim.ring_proxy import ProxyBuilder

DOWN_WORLD = np.array([0.0, 0.0, -1.0])


@dataclass
class PartTruth:
    drawer: str
    handle: str  # the handle body's name (the part id)
    model_name: str  # the handle asset, e.g. CabinetHandle050
    body: int
    joint: int
    joint_name: str
    pos: np.ndarray  # world position of the body
    rot: np.ndarray  # world rotation of the body (3, 3)
    q: float
    q_range: tuple[float, float]
    axis_world: np.ndarray
    anchor_world: np.ndarray
    prims: list[rh.Prim]
    parent_body: str

    def to_part_frame(self, v: np.ndarray, point: bool = False) -> np.ndarray:
        return self.rot.T @ ((v - self.pos) if point else v)


def read_part(env) -> PartTruth:
    """The target drawer's handle and joint from the environment's current (reset) state."""
    model, data = env.sim.model._model, env.sim.data._data
    drawer = env.drawer.name
    bodies = [
        b
        for b in range(model.nbody)
        if model.body(b).name.startswith(drawer) and scan.PART_BODY.search(model.body(b).name)
    ]
    if len(bodies) != 1:
        raise RuntimeError(f"{drawer}: expected one handle body, found {[model.body(b).name for b in bodies]}")
    body = bodies[0]
    joint = scan._joint_above(env.sim.model, body)
    if joint is None or model.jnt_type[joint] != scan.SLIDE:
        raise RuntimeError(f"{drawer}: the handle has no sliding joint above it")
    geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] == body]
    mesh = next((model.mesh(int(model.geom_dataid[g])).name for g in geoms if model.geom_type[g] == 7), "")
    prims = [
        rh.Prim(
            int(model.geom_type[g]),
            tuple(model.geom_size[g]),
            tuple(model.geom_pos[g]),
            tuple(model.geom_quat[g]),
            tuple(model.geom_aabb[g]) if model.geom_type[g] == 7 else None,
        )
        for g in geoms
        if model.geom_contype[g] or model.geom_conaffinity[g]
    ]
    return PartTruth(
        drawer=drawer,
        handle=model.body(body).name,
        model_name=mesh.split("door_handle_")[-1].removesuffix("_vis") if mesh else "",
        body=body,
        joint=int(joint),
        joint_name=model.joint(joint).name,
        pos=data.xpos[body].copy(),
        rot=data.xmat[body].reshape(3, 3).copy(),
        q=float(data.qpos[model.jnt_qposadr[joint]]),
        q_range=tuple(float(x) for x in model.jnt_range[joint]),
        axis_world=data.xaxis[joint].copy(),
        anchor_world=data.xanchor[joint].copy(),
        prims=prims,
        parent_body=model.body(int(model.body_parentid[body])).name,
    )


def handle_shape(part: PartTruth) -> rh.HandleShape:
    lo, hi = part.q_range
    open_sign = -1.0 if lo < 0 else 1.0
    return rh.analyse(part.prims, part.to_part_frame(part.axis_world * open_sign))


def door_state_at(env, part: PartTruth, q: float) -> float:
    """RoboCasa's own opened fraction of the target drawer with its joint at `q` (`Drawer.get_door_state`, the number
    the success test of OpenDrawer reads: -q over 0.55 x the drawer's depth, not over the joint's range)."""
    sim_data = env.sim.data
    adr = env.sim.model.get_joint_qpos_addr(part.joint_name)
    before = sim_data.qpos[adr]
    sim_data.qpos[adr] = q
    env.sim.forward()
    try:
        return float(next(iter(env.drawer.get_door_state(env=env).values())))
    finally:
        sim_data.qpos[adr] = before
        env.sim.forward()


def q_for_progress(env, part: PartTruth, progress: float) -> float:
    """The joint value at which RoboCasa's opened fraction of the drawer is `progress`. The fraction is linear in q, so
    two evaluations of RoboCasa's own function give the scale; the result is checked against it."""
    lo, hi = part.q_range
    open_sign = -1.0 if lo < 0 else 1.0
    probe = part.q + open_sign * 0.1
    now = door_state_at(env, part, part.q)
    per_metre = (door_state_at(env, part, probe) - now) / 0.1
    q = part.q + open_sign * (progress - now) / per_metre
    if not lo <= q <= hi:
        raise ValueError(
            f"{part.drawer}: the joint range {lo:.3f}..{hi:.3f} does not reach progress {progress} (q = {q:.3f})"
        )
    if abs(door_state_at(env, part, q) - progress) > 1e-4:
        raise ValueError(f"{part.drawer}: the opened fraction is not linear in q near {q:.3f}")
    return float(q)


def build_motion(env, part: PartTruth, cfg: dict) -> Motion:
    lo, hi = part.q_range
    travel = cfg["travel"]
    return Motion(
        joint_type="slide",
        joint=part.joint_name,
        axis=part.to_part_frame(part.axis_world),
        point=part.to_part_frame(part.anchor_world, point=True),
        open_sign=-1.0 if lo < 0 else 1.0,
        q=part.q,
        q_target=q_for_progress(env, part, travel["target_progress"]),
        q_range=[lo, hi],
        success_threshold=travel["success_threshold"],
        target_progress=travel["target_progress"],
    )


def build_grasps(part: PartTruth, shape: rh.HandleShape, cfg: dict, proxies: ProxyBuilder) -> tuple[dict, dict]:
    """Every candidate of the config as a `Grasp` (those the handle allows) and the reasons for the others."""
    down = part.to_part_frame(DOWN_WORLD)
    pad = float(-np.mean(proxies.at_gap(0.04).pos[[1, 3], 2]))
    grasps, refused = {}, {}
    for name, spec in cfg["candidates"].items():
        try:
            grasps[name] = rcand.build_grasp(
                name, spec, shape, down, proxies.gap_range, cfg["open_margin_m"], cfg["post_margin_m"], pad
            )
        except rcand.GraspNotPossible as exc:
            refused[name] = str(exc)
    return grasps, refused


def sweep_candidates(env, part: PartTruth, motion: Motion, grasps: dict, proxies: ProxyBuilder, cfg: dict) -> dict:
    """name -> `Feasibility` for every grasp: the interaction sphere along the travel (see `ring_sweep`)."""
    model, data = env.sim.model._model, env.sim.data._data
    threshold, cap = cfg["clearance"]["threshold_m"], cfg["clearance"]["cap_m"]
    q_values = rsw.q_steps(motion.q, motion.q_target, cfg["travel"]["step_m"])
    others = rsw.obstacle_geoms(model, part.body)
    names = lambda g: model.geom(g).name  # noqa: E731
    out = {}
    for name, grasp in grasps.items():
        pose = grasp.target_pose
        frame = (np.asarray(pose["pos"]), np.asarray(pose["rot"]))
        res = rsw.sweep(model, data.qpos, part.joint, q_values, part.body, proxies.at_gap(grasp.hold_width),
                        frame, others, cap)
        first = rsw.sweep(model, data.qpos, part.joint, q_values[:1], part.body, proxies.at_gap(grasp.width),
                          frame, others, cap)
        summary = rsw.summarise(res, threshold, names)
        static = rsw.summarise(res, threshold, names, static=True)
        out[name] = Feasibility(
            static=static,
            grasp=name,
            threshold=threshold,
            clearance_open_q0=float(first.clearance.min()),
            curve={
                "progress": res.progress.round(4).tolist(),
                "clearance": res.clearance.round(5).tolist(),
                "static": res.static.round(5).tolist(),
            },
            **summary,
        )
    return out


def build_record(env, cfg: dict, proxies: ProxyBuilder, meta: dict) -> tuple[Record, PartTruth, rh.HandleShape, dict]:
    """The record of the loaded scene with g1 and the configured g2, feasibility included; and what was refused."""
    part = read_part(env)
    shape = handle_shape(part)
    if not shape.is_ring:
        raise rcand.GraspNotPossible(f"not a closed-loop bar: {shape.reason}")
    grasps, refused = build_grasps(part, shape, cfg, proxies)
    motion = build_motion(env, part, cfg)
    feas = sweep_candidates(env, part, motion, grasps, proxies, cfg)
    ids = {rid: cand for rid, cand in cfg["record"].items() if cand in grasps}  # record id -> candidate name
    record = Record(
        part=Part(id=part.handle, role="drawer_handle", parent_frame=part.parent_body, model=part.model_name),
        grasps=[replace(grasps[cand], id=rid) for rid, cand in ids.items()],
        motion=motion,
        feasibility=[replace(feas[cand], grasp=rid) for rid, cand in ids.items()],
        selected=cfg["selected"] if cfg["selected"] in ids else None,
        meta=meta,
    )
    return record, part, shape, {"grasps": grasps, "feasibility": feas, "refused": refused}
