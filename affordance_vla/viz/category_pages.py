"""R1 review pages of the category-level labels (AFFO-63, S4-1): one page per test instance.

Reads only files written by `scripts/affordance/s4_1_gen_labels.py` (view maps, rgb, `category_event.npz`) and the
category model; no simulator. Fixed colours of the review standard v1: truth green, map / model red, plan blue,
gripper path orange, candidates not selected grey, fields filled from the truth on yellow. 3D is in the robot base
frame, distances in cm, angles in degrees. Annotations in English.

An instance page (`instance_page`): the category-frame map (3D) -> carried to this instance (3D, front and top) ->
projected into both cameras (5 layers, the label row above the per-demonstration truth row), the demonstrations
drawn, and the numbers (landing, closing-axis error, shape).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from affordance_vla.affordance import io as aio
from affordance_vla.affordance.labels import Target, paint_view
from affordance_vla.viz import draw
from affordance_vla.viz.style import INK, MUTE, TRUTH, save, setup

MODEL, PLAN, GRIPPER, GREY, FILLED = "#d6432f", "#2f6fd6", "#f08a1e", "#9a9a9a", "#fff2a8"
ARROW_M = 0.05  # every 3D arrow is 5 cm long
VIEWS = {"front": (12, -90), "top-down": (88, -90)}  # (elevation, azimuth), degrees; base frame x forward
LAYER_NAMES = ("score", "closing line", "approach", "contact depth (cm)", "confidence")
HIT_CM, OFF_CM = 3.0, 10.0  # the thresholds of the review standard (C)


def angle_deg(a: np.ndarray, b: np.ndarray, line: bool = True) -> float:
    c = abs(float(np.dot(a, b))) if line else float(np.dot(a, b))
    return float(np.degrees(np.arccos(np.clip(c / (np.linalg.norm(a) * np.linalg.norm(b)), -1.0, 1.0))))


def load_frame(root: Path, frame: str = "far") -> dict:
    """The two view maps, the two rgb images and the record of one label frame folder `<root>/<frame>/`."""
    import cv2

    d = Path(root) / frame
    views = sorted(d.glob("view_*.npz"))
    return {
        "views": [aio.load_view(p) for p in views],
        "rgb": [cv2.cvtColor(cv2.imread(str(d / f"rgb_{p.stem[5:]}.png")), cv2.COLOR_BGR2RGB) for p in views],
        "info": json.loads((d / "targets.json").read_text()),
    }


def load_event(root: Path) -> dict:
    z = np.load(Path(root) / "category_event.npz", allow_pickle=False)
    out = {k: z[k] for k in z.files}
    out["body_point_base"] = out["point_per_step"][int(out["event_step"])]  # the label's contact point, base frame
    return out


def truth_view(vm, ev: dict, sigma_m: float = 0.02):
    """The map of the demonstrated grasp alone, painted like the labels (same depth / instance layers)."""
    t = Target(1, "demo", ev["demo_contact_base"], ev["demo_closing_base"], ev["demo_approach_base"], sigma_m)
    return paint_view(vm.camera, vm.depth, vm.inst, [t], True, "ray", True, True)


def header(fig, lines: list[str], bad: bool = False) -> None:
    fig.text(0.01, 0.995, lines[0], va="top", fontsize=13, fontweight="bold", color=MODEL if bad else INK)
    for k, line in enumerate(lines[1:]):
        fig.text(0.01, 0.972 - 0.019 * k, line, va="top", fontsize=8.6, color=MUTE)


def arrows3d(ax, p, closing, approach, motion, color, lw=2.4, label=None) -> None:
    p = np.asarray(p, float)
    h = ARROW_M / 2
    ax.plot(*zip(p - h * closing, p + h * closing), color=color, lw=lw, solid_capstyle="round", zorder=10)
    ax.quiver(*p, *(ARROW_M * np.asarray(approach)), color=color, lw=lw * 0.6, arrow_length_ratio=0.35, zorder=10)
    if motion is not None and np.linalg.norm(motion) > 0.5:
        ax.quiver(*p, *(ARROW_M * np.asarray(motion)), color=color, lw=lw * 0.6, arrow_length_ratio=0.35, ls=":")
    ax.scatter(*p, s=70, color=color, edgecolors="white", linewidths=1.0, depthshade=False, zorder=11, label=label)


def _limits(ax, centre: np.ndarray, half: float) -> None:
    ax.set_xlim(centre[0] - half, centre[0] + half)
    ax.set_ylim(centre[1] - half, centre[1] + half)
    ax.set_zlim(centre[2] - half, centre[2] + half)
    ax.set_box_aspect((1, 1, 1))
    ax.tick_params(labelsize=6)


def field_panel(ax, model_field, label: str) -> None:
    """The category-frame map: the summed grasps on the sources' surface points (3D, category units)."""
    pts, tot = model_field.points, model_field.total
    top = tot > 0.02 * tot.max()
    ax.scatter(*pts[~top].T, s=1.2, c=GREY, alpha=0.25, linewidths=0, depthshade=False)
    sc = ax.scatter(*pts[top].T, s=5, c=tot[top] / tot.max(), cmap="Reds", vmin=0, vmax=1, linewidths=0)
    ax.set_title(f"{label}: category-frame map ({model_field.grasps} grasps)", fontsize=8.5, loc="left")
    ax.set_box_aspect(np.ptp(pts, axis=0) + 1e-6)
    ax.tick_params(labelsize=6)
    ax.set_xlabel("category units", fontsize=6)
    return sc


def carried_panel(ax, ev: dict, view: tuple, title: str) -> None:
    """Instance in the base frame (cm ticks): surface by carried score, label red, demo truth green."""
    s = ev["surface_base"].astype(float)
    sc = ev["surface_score"].astype(float)
    cent = np.asarray(ev["demo_contact_base"], float)
    near = np.linalg.norm(s - cent, axis=1) < 0.16
    ax.scatter(*s[near].T, s=3.5, c=sc[near], cmap="Reds", vmin=0, vmax=max(sc.max(), 1e-6), linewidths=0)
    arrows3d(
        ax,
        ev["body_point_base"],
        ev["closing"],
        ev["approach"],
        ev["motion"],
        MODEL,
        label="category label",
    )
    arrows3d(
        ax, ev["demo_contact_base"], ev["demo_closing_base"], ev["demo_approach_base"], None, TRUTH, label="demo truth"
    )
    _limits(ax, cent, 0.12)
    ax.view_init(*view)
    ax.set_title(title, fontsize=8.5, loc="left")
    ax.set_xlabel("x fwd (m)", fontsize=6)
    ax.set_ylabel("y left (m)", fontsize=6)


def layer_row(axs, vm, rgb, truth: bool) -> None:
    """Five layers of one map on one camera (the standard's B): score, closing, approach, contact depth, confidence."""
    colour = TRUTH if truth else MODEL
    size = rgb.shape[0]
    for k, ax in enumerate(axs):
        draw.show_image(ax, rgb, dim=0.25)
        ax.set_title(LAYER_NAMES[k] + (" - truth" if truth else " - label"), fontsize=7, loc="left", color=colour)
    on = vm.score >= 0.5
    draw.heat(axs[0], vm.score, size, cmap="magma", mask=vm.score > 0.02)
    if vm.dir3d is not None and on.any():
        g = draw.cell_geometry(vm, 0.5, stride=3, topk=60)
        if len(g["p"]):
            draw.draw_lines(axs[1], vm, g, colour)
            draw.draw_arrows(axs[2], vm, g, colour)
    if vm.cdepth is not None:
        draw.heat(axs[3], vm.cdepth * 100, size, cmap="viridis", vmin=20, vmax=120, mask=on)
    draw.heat(axs[4], vm.conf, size, cmap="Blues", mask=vm.score > 0.02)


def demo_strip(axs, frames: list[dict], events: list[dict], eps: list[int]) -> None:
    """One rgb per drawn demonstration (left camera) with the label (red) and the truth (green)."""
    for ax, fr, ev, ep in zip(axs, frames, events, eps):
        vm = fr["views"][0]
        draw.show_image(ax, fr["rgb"][0])
        d = 100 * np.linalg.norm(ev["body_point_base"] - ev["demo_contact_base"])
        draw.draw_candidate(
            ax, vm.camera, ev["demo_contact_base"], ev["demo_closing_base"], ev["demo_approach_base"], TRUTH
        )
        draw.draw_candidate(ax, vm.camera, ev["body_point_base"], ev["closing"], ev["approach"], MODEL)
        ax.set_title(f"demo {ep}: label-truth {d:.1f} cm", fontsize=7.5, loc="left")


def instance_page(
    out: Path,
    name: str,
    head: list[str],
    model_field,
    demos: list[dict],
    numbers: dict,
    seed_note: str = "",
) -> Path:
    """`demos`: dicts with `ep`, `event` (load_event), `frame` (load_frame). The first demo is drawn in full."""
    setup()
    first = demos[0]
    ev, fr = first["event"], first["frame"]
    fig = plt.figure(figsize=(17, 20))
    gs = fig.add_gridspec(
        7,
        5,
        height_ratios=[2.6, 1, 1, 1, 1, 1.1, 0.45],
        top=0.92,
        bottom=0.02,
        left=0.04,
        right=0.98,
        hspace=0.32,
        wspace=0.12,
    )
    ax = fig.add_subplot(gs[0, 0], projection="3d")
    field_panel(ax, model_field, name)
    for k, (vname, view) in enumerate(VIEWS.items()):
        a = fig.add_subplot(gs[0, 1 + 2 * k : 3 + 2 * k], projection="3d")
        carried_panel(a, ev, view, f"carried to this instance - {vname}")
        if k == 0:
            a.legend(fontsize=7, loc="upper left")
    for c in range(2):
        truth_vm = truth_view(fr["views"][c], ev)
        layer_row([fig.add_subplot(gs[1 + 2 * c, j]) for j in range(5)], fr["views"][c], fr["rgb"][c], False)
        layer_row([fig.add_subplot(gs[2 + 2 * c, j]) for j in range(5)], truth_vm, fr["rgb"][c], True)
    demo_strip(
        [fig.add_subplot(gs[5, j]) for j in range(min(4, len(demos)))],
        [d["frame"] for d in demos],
        [d["event"] for d in demos],
        [d["ep"] for d in demos],
    )
    lines = [f"{k}: {v}" for k, v in numbers.items()]
    fig.text(0.04, 0.065, "\n".join(lines), va="top", fontsize=8.8, family="monospace", color=INK)
    header(fig, [f"Instance page: {name}", *head, seed_note])
    return save(fig, out)
