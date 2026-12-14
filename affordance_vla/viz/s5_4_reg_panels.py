"""R2 review pack, K-Pred-Reg: route B's map (panel B) and decoding (panel C) of one episode (AFFO-73).

Route B has no dense head output: its "map" is the category map carried onto the observed points of the registered mug
(`s5_4_plans.register_map`): every point of the cluster coloured by its carried score, only the handle region competing for the peak.
Panel B shows that cloud projected into both views and from above (x, y), with the fitted body circle and the handle's azimuth; panel C
the selected contact (red star), the true contact (green star) and their distance with the S3-2 colour classes. The truth is the
category-level contact (`s5_1_render_frames.py`), the same the plan oracle uses.

Files of the episode under `<bundle>/episodes/<cell>_<index>/K-Pred-Reg/reg/` (`s5_4_make_bundle.py`): `frames.npz` (S5-1's episode-start
frame: rgb, depth, K, T), `plan.json` (the plan file the closed loop read), `reg_map.npz` (`register_map`; absent when no handle registered).
"""

from __future__ import annotations

import json

import numpy as np

from affordance_vla.affordance.lift import project
from affordance_vla.affordance.schema import Camera
from affordance_vla.plan.rc365_map_plan import Framed, s2_1_pose
from affordance_vla.viz.draw import show_image
from affordance_vla.viz.r0_data import hit_class
from affordance_vla.viz.r0_style import HIT_COLOR, INK, MODEL, MUTE, OTHER, TRUTH, VIEW_NAME, no_data

MISSING = "no data: K-Pred-Reg's frames or plan of this episode were not kept in the bundle"
SIZE = 224


class RegEpisode:
    """What the two panels need, read from `<episode folder>/reg/`."""

    def __init__(self, folder):
        z = np.load(folder / "frames.npz")
        self.rgb, self.depth = z["rgb"], z["depth"]
        self.cameras = [Camera(f"view{v}", z["K"][v], z["T"][v], (SIZE, SIZE)) for v in range(2)]
        self.plan = json.loads((folder / "plan.json").read_text())
        pose = s2_1_pose(np.asarray(self.plan["s21_R"], float), np.asarray(self.plan["s21_t"], float))
        self.truth = pose.from_world(Framed("world", np.asarray(self.plan["gt"]["contact_world"], float))).xyz
        record = self.plan["record"]
        self.selected = None
        if record is not None:
            grasp = next(g for g in record["grasps"] if g["id"] == record["selected"])
            self.selected = np.asarray(grasp["point"], float)
        self.map = dict(np.load(folder / "reg_map.npz")) if (folder / "reg_map.npz").exists() else None
        self.status = self.plan["status"]

    @property
    def error_cm(self) -> float | None:
        return None if self.selected is None else 100 * float(np.linalg.norm(self.selected - self.truth))


def load(ep) -> RegEpisode | None:
    folder = ep.folder / "reg"
    return RegEpisode(folder) if (folder / "frames.npz").exists() and (folder / "plan.json").exists() else None


def _star(ax, cam, point, colour, size=95, z=8) -> None:
    uv, depth = project(cam, np.asarray(point, float))
    if np.isfinite(uv).all() and depth[0] > 0:
        ax.scatter(*uv[0], s=size, marker="*", c=colour, edgecolors="white", linewidths=0.8, zorder=z)


def panel_map(fig, subgrid, ep) -> None:
    r = load(ep)
    if r is None:
        no_data(fig.add_subplot(subgrid[:, :]), MISSING, 7)
        return
    if r.map is None:
        no_data(fig.add_subplot(subgrid[:, :]), f"route B registered no handle on this frame ({r.status})", 7)
        return
    m = r.map
    axes = [fig.add_subplot(subgrid[:2, 0:2]), fig.add_subplot(subgrid[:2, 2:4]), fig.add_subplot(subgrid[2:, 1:4])]
    for v in range(2):
        ax = axes[v]
        show_image(ax, r.rgb[v], dim=0.45)
        uv, depth = project(r.cameras[v], m["points"])
        ok = np.isfinite(uv).all(axis=1) & (depth > 0)
        sc = ax.scatter(uv[ok, 0], uv[ok, 1], c=m["score"][ok], cmap="viridis", vmin=0, vmax=1, s=5, zorder=4)
        _star(ax, r.cameras[v], r.truth, TRUTH, 70)
        ax.set_title(f"B · carried score, {VIEW_NAME[v]}", loc="left", fontsize=7)
    cb = axes[1].figure.colorbar(sc, ax=axes[:2], fraction=0.03, pad=0.01, location="bottom")
    cb.ax.tick_params(labelsize=5)
    top = axes[2]
    pts = m["points"]
    top.scatter(pts[:, 0], pts[:, 1], c=m["score"], cmap="viridis", vmin=0, vmax=1, s=6, zorder=3)
    angle = np.linspace(0, 2 * np.pi, 80)
    cx, cy = m["centre_xy"]
    top.plot(cx + m["radius"] * np.cos(angle), cy + m["radius"] * np.sin(angle), color=MUTE, lw=0.7, zorder=2)
    top.annotate(
        "",
        xy=(cx + 0.06 * np.cos(m["azimuth"]), cy + 0.06 * np.sin(m["azimuth"])),
        xytext=(cx, cy),
        arrowprops={"arrowstyle": "->", "color": OTHER, "lw": 0.9},
        zorder=2,
    )
    top.scatter(*r.truth[:2], s=85, marker="*", c=TRUTH, edgecolors="white", linewidths=0.7, zorder=6)
    if r.selected is not None:
        top.scatter(*r.selected[:2], s=85, marker="*", c=MODEL, edgecolors="white", linewidths=0.7, zorder=7)
    top.set_aspect("equal")
    top.tick_params(labelsize=5)
    top.set_title(
        f"B · top view (x, y, m): fit inliers {float(m['inlier_share']):.2f}, handle azimuth = grey arrow",
        loc="left",
        fontsize=6,
    )


def panel_decode(axes, ep) -> None:
    r = load(ep)
    if r is None:
        for ax in axes:
            no_data(ax, MISSING, 7)
        return
    klass = hit_class(r.error_cm)
    for v, ax in enumerate(axes):
        show_image(ax, r.rgb[v], dim=0.25)
        if r.selected is not None:
            _star(ax, r.cameras[v], r.selected, MODEL, 95, 6)
            uv, depth = project(r.cameras[v], r.selected)
            if np.isfinite(uv).all() and depth[0] > 0:
                ax.text(
                    uv[0, 0] + 4,
                    uv[0, 1] - 4,
                    f"c0 {float(r.plan['register_info']['inlier_share']):.2f}",
                    fontsize=5.8,
                    color=MODEL,
                    bbox={"fc": "white", "ec": "none", "alpha": 0.6, "pad": 0.4},
                    zorder=7,
                )
        _star(ax, r.cameras[v], r.truth, TRUTH)
        ax.set_title(f"C · {VIEW_NAME[v]}", loc="left", fontsize=8.5)
    msg = (
        f"nothing decoded ({r.status})"
        if r.error_cm is None
        else f"selected c0: {r.error_cm:.1f} cm from the true contact  →  {klass}"
    )
    axes[0].set_xlabel(msg, fontsize=7.5, loc="left", color=HIT_COLOR[klass], fontweight="bold")
    axes[1].set_xlabel(
        "one candidate (handle-region peak, no NMS); confidence = circle-fit inlier share",
        fontsize=5.5,
        loc="left",
        color=INK,
    )
