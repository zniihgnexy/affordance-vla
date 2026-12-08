"""The overlay picture of one scene: the candidate grasps drawn on the rendered drawer, coloured by their smallest
clearance along the travel, with the closing lines, the sliding axis and its end, and the clearance curves
(AFFO-45; server, offscreen rendering, CPU).

Left: the scene from a free camera (the robot hidden), with for every candidate the closing line, the approach arrow
and, for the candidates in `hands`, the wireframe of the gripper proxy (hand, fingers, pads). Colour = the smallest
clearance over the travel (red: touching or penetrating; green: 4 cm or more). The sliding axis runs from the handle
to q*, with ticks at every quarter; a cross marks where a candidate is first blocked.
Right: clearance against travel for every candidate: solid = against everything that is not the target, dashed =
against what does not move with the drawer (the part of the picture that changes along the travel).
"""

from __future__ import annotations

import copy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from affordance_vla.sim import ring_sweep as rsw  # noqa: E402
from affordance_vla.sim.ring_proxy import ProxyBuilder  # noqa: E402

SIZE = (720, 960)  # render height, width
CMAP = plt.get_cmap("RdYlGn")
CLEARANCE_RANGE_CM = (-2.0, 4.0)
CAND_COLORS = {"g1": "#1f77b4", "g2_post_pos": "#9467bd", "g2_post_neg": "#8c564b", "g2_over": "#ff7f0e"}
BOX_EDGES = [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


class Camera:
    """A pinhole camera read back from MuJoCo's scene after rendering."""

    def __init__(self, scene, fovy_deg: float, size: tuple[int, int]):
        cam = scene.camera[0]
        self.pos, self.forward, self.up = (np.array(x, dtype=float) for x in (cam.pos, cam.forward, cam.up))
        self.right = np.cross(self.forward, self.up)
        h, w = size
        self.focal, self.centre = 0.5 * h / np.tan(np.radians(fovy_deg) / 2), (w / 2, h / 2)

    def project(self, points: np.ndarray) -> np.ndarray:
        rel = np.atleast_2d(points) - self.pos
        x, y, z = rel @ self.right, rel @ self.up, rel @ self.forward
        return np.stack([self.centre[0] + self.focal * x / z, self.centre[1] - self.focal * y / z], axis=1)


def render_scene(env, joint: int, q: float, look_at: np.ndarray, direction: np.ndarray, distance: float):
    """RGB image and `Camera` of the scene with the drawer's joint at `q` and the robot hidden, seen from `direction`
    (world, from the look-at point towards the camera)."""
    model = copy.copy(env.sim.model._model)
    data = copy.copy(env.sim.data._data)
    model.vis.global_.offheight, model.vis.global_.offwidth = SIZE
    data.qpos[model.jnt_qposadr[joint]] = q
    mujoco.mj_forward(model, data)
    robot = rsw.robot_geom_mask(model)
    model.geom_rgba[robot, 3] = 0.0
    d = direction / np.linalg.norm(direction)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = look_at
    cam.distance = distance
    cam.azimuth = float(np.degrees(np.arctan2(-d[1], -d[0])))
    cam.elevation = float(-np.degrees(np.arcsin(d[2])))
    with mujoco.Renderer(model, *SIZE) as renderer:
        renderer.update_scene(data, camera=cam)
        image = renderer.render().copy()
        camera = Camera(renderer.scene, float(model.vis.global_.fovy), SIZE)
    return image, camera, data.xpos[int(model.jnt_bodyid[joint])].copy()


def _color(min_cm: float):
    lo, hi = CLEARANCE_RANGE_CM
    return CMAP(float(np.clip((min_cm - lo) / (hi - lo), 0, 1)))


def _hand_edges(model, proxy, origin: np.ndarray, rot: np.ndarray) -> np.ndarray:
    """(n_edges, 2, 3) world segments of the AABBs of the proxy's geoms."""
    segs = []
    for g, pos, mat in zip(proxy.geoms, proxy.pos, proxy.rot):
        centre, half = model.geom_aabb[g][:3], model.geom_aabb[g][3:]
        corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half + centre
        world = origin + (pos + corners @ mat.T) @ rot.T
        segs += [world[[i, j]] for i, j in BOX_EDGES]
    return np.array(segs)


def _draw_state(ax, env, part, motion, grasps, feasibility, proxies, q: float, look, direction, distance, hands, label):
    """One panel: the scene with the drawer at joint value `q` and every candidate where it then is."""
    model = env.sim.model._model
    image, cam, _ = render_scene(env, part.joint, q, look, direction, distance)
    # the handle body's pose at `q`: it slides along the joint axis from where it is now
    shift = (q - part.q) * part.axis_world
    pos = part.pos + shift
    world = lambda v: pos + part.rot @ np.asarray(v)  # noqa: E731
    ax.imshow(image)
    ax.set_axis_off()
    for k, (name, g) in enumerate(grasps.items()):
        f = feasibility[name]
        color = _color(f.min_clearance * 100)
        p = world(g.point)
        half = g.hold_width / 2 + 0.03
        line = np.array([p - half * (part.rot @ g.closing), p + half * (part.rot @ g.closing)])
        ax.plot(*cam.project(line).T, "-", color=color, lw=4, solid_capstyle="round")
        a = part.rot @ np.asarray(g.approach)
        ax.annotate("", xy=cam.project(p)[0], xytext=cam.project(p - 0.07 * a)[0],
                    arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2.5})
        if name in hands:
            segs = _hand_edges(model, proxies.at_gap(g.hold_width), world(g.target_pose["pos"]),
                               part.rot @ np.asarray(g.target_pose["rot"]))
            for seg in segs:
                ax.plot(*cam.project(seg).T, "-", color=color, lw=0.9, alpha=0.9)
        text = f"{name} {f.min_clearance * 100:+.1f} cm"
        ax.text(*(cam.project(p)[0] + [12, -22 - 26 * k]), text, fontsize=9, color="k",
                bbox={"facecolor": (*color[:3], 0.9), "edgecolor": "none", "pad": 1.5})
    ax.set_title(label, fontsize=10)
    return cam


def draw_overlay(env, part, motion, grasps: dict, feasibility: dict, cfg: dict, out_png: Path, title: str,
                 hands: tuple[str, ...] = ("g1", "g2_post_pos")) -> None:
    out_w = part.rot @ np.asarray(motion.open_direction)  # the direction the drawer opens (world)
    travel = abs(motion.travel)
    centre = part.pos + part.rot @ np.mean([g.point for g in grasps.values()], axis=0)
    side = np.cross([0, 0, 1.0], out_w)
    direction = 0.55 * out_w + 0.85 * side + 0.35 * np.array([0, 0, 1.0])
    look, distance = centre + 0.5 * travel * out_w, 0.75 + 1.3 * travel
    fig = plt.figure(figsize=(22, 6.4))
    grid = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.03, 0.95], wspace=0.35)
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[0, 3])]
    proxies = ProxyBuilder(env)
    for ax, q, label in ((axes[0], motion.q, f"start (joint value {round(motion.q * 100)} cm)"),
                         (axes[1], motion.q_target, f"end of the travel, q* = {round(motion.q_target * 100)} cm")):
        cam = _draw_state(
            ax, env, part, motion, grasps, feasibility, proxies, q, look, direction, distance, hands, label
        )
        ends = np.array([centre, centre + travel * out_w])
        ax.plot(*cam.project(ends).T, "k--", lw=1.5)
        ax.plot(*cam.project(centre + travel * out_w * np.array([[0.25], [0.5], [0.75]])).T, "k|", ms=9)
        ax.plot(*cam.project(centre + travel * out_w).T, "k*", ms=13)
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(*CLEARANCE_RANGE_CM))
    bar = fig.colorbar(sm, cax=fig.add_subplot(grid[0, 2]), label="smallest clearance over the travel (cm)")
    bar.ax.yaxis.set_ticks_position("left")
    bar.ax.yaxis.set_label_position("left")
    bx = axes[2]
    for name, f in sorted(feasibility.items(), key=lambda kv: kv[0] != "g1"):
        curve = np.asarray(f.curve["clearance"]).min(axis=1) * 100
        static = np.asarray(f.curve["static"]).min(axis=1) * 100
        prog = np.asarray(f.curve["progress"]) * travel * 100
        width = 4.0 if name == "g1" else 2.2
        bx.plot(prog, curve, "-", color=CAND_COLORS.get(name), lw=width, label=name, alpha=0.9)
        bx.plot(prog, static, "--", color=CAND_COLORS.get(name), lw=1.4)
    bx.axhline(cfg["clearance"]["threshold_m"] * 100, color="r", ls=":", lw=1.5)
    bx.set_xlabel("drawer travel (cm)")
    bx.set_ylabel("clearance (cm)")
    bx.set_ylim(-9, cfg["clearance"]["cap_m"] * 100 + 0.5)
    bx.grid(alpha=0.3)
    bx.legend(loc="upper left", fontsize=9)
    bx.set_title("solid: all obstacles; dashed: only what does not move with the drawer;\n"
                 "red dotted: feasibility line", fontsize=9)
    fig.suptitle(title, fontsize=12)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=100)
    plt.close(fig)
