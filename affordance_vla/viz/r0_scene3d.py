"""R0 review panel D: the scene as a point cloud in the robot base frame (the heads' frame, x forward, y left, z up), seen
from the front and from above, with the predicted and the true contact, closing line, approach and motion (matplotlib,
orthographic; no 3D toolkit). Points: the sensor depth of both views lifted with the calibrated cameras. Lines and
arrows are 5 cm long; the four errors are printed in the title strip.
"""

from __future__ import annotations

import numpy as np

from affordance_vla.affordance.lift import lift_depth
from affordance_vla.viz.r0_data import Episode
from affordance_vla.viz.r0_style import ARROW_M, INK, MODEL, MUTE, TRUTH

MIN_HALF_M = 0.30
VIEWS = {  # name: (horizontal axis, sign, vertical axis, sign)  -- front: y to the viewer's left, z up; top: y left, x up
    "front (looking along +x)": (1, -1, 2, 1),
    "top (looking down)": (1, -1, 0, 1),
}
AXIS_NAME = ("x forward", "y left", "z up")


def cloud(ep: Episode, centre: np.ndarray, half: float, stride: int = 1) -> tuple[np.ndarray, np.ndarray]:
    pts, cols = [], []
    for v, cam in enumerate(ep.cameras):
        p = lift_depth(cam, ep.depth[v])[::stride, ::stride].reshape(-1, 3)
        c = ep.rgb[v][::stride, ::stride].reshape(-1, 3) / 255.0
        ok = np.isfinite(p).all(1) & (np.abs(p - centre) <= half).all(1)
        pts.append(p[ok])
        cols.append(c[ok])
    return np.concatenate(pts), np.concatenate(cols)


def _items(ax, h: int, hs: int, v: int, vs: int, point, closing, approach, motion, color: str, label: str) -> None:
    def at(p):
        return hs * p[h], vs * p[v]

    p = np.asarray(point, float)
    if closing is not None:
        a, b = p - ARROW_M / 2 * np.asarray(closing), p + ARROW_M / 2 * np.asarray(closing)
        ax.plot(*zip(at(a), at(b)), color=color, lw=2.6, solid_capstyle="round", zorder=6)
    for vec, style in ((approach, "-|>"), (motion, "simple")):
        if vec is not None:
            q = p + ARROW_M * np.asarray(vec)
            ax.annotate(
                "",
                xy=at(q),
                xytext=at(p),
                arrowprops={
                    "arrowstyle": style if style == "-|>" else "->",
                    "color": color,
                    "lw": 1.6 if style == "-|>" else 1.4,
                    "ls": "-" if style == "-|>" else (0, (2, 1.5)),
                    "shrinkA": 0,
                    "shrinkB": 0,
                    "mutation_scale": 9,
                },
                zorder=6,
            )
    ax.scatter(*at(p), s=70, color=color, edgecolors="white", linewidths=1.0, zorder=7, label=label)


def panel_scene3d(axes, ep: Episode) -> None:
    """D: front and top view. Solid arrow = approach, dashed arrow = post-contact motion (truth only: the record has none)."""
    t, s = ep.truth, ep.selected
    both = [t["point"]] + ([s["point"]] if s else [])
    centre = np.mean(both, axis=0)
    half = max(MIN_HALF_M, 0.6 * float(np.linalg.norm(both[0] - both[-1])) + 0.15)
    pts, cols = cloud(ep, centre, half)
    for ax, (name, (h, hs, v, vs)) in zip(axes, VIEWS.items()):
        ax.scatter(hs * pts[:, h], vs * pts[:, v], c=cols, s=3.0, linewidths=0, zorder=1)
        _items(ax, h, hs, v, vs, t["point"], t["closing"], t["approach"], t["motion"], TRUTH, "truth")
        if s:
            _items(ax, h, hs, v, vs, s["point"], s["closing"], s["approach"], None, MODEL, "map (selected)")
        ax.set_xlim(hs * centre[h] - half, hs * centre[h] + half) if hs > 0 else ax.set_xlim(
            hs * centre[h] + half, hs * centre[h] - half
        )
        ax.set_ylim(vs * centre[v] - half, vs * centre[v] + half)
        ax.set_aspect("equal")
        ax.set_title(f"D · {name}", loc="left", fontsize=8.5)
        ax.set_xlabel(
            f"{AXIS_NAME[h]} (m, base frame; axis flipped)" if hs < 0 else AXIS_NAME[h], fontsize=6.5, color=MUTE
        )
        ax.set_ylabel(AXIS_NAME[v], fontsize=6.5, color=MUTE)
        ax.tick_params(labelsize=6)
    e = ep.errors
    motion = "n/a (grasp)" if t["motion"] is None else "no map value (record has no motion)"
    txt = (
        "no map decoded"
        if s is None
        else f"contact {e['contact_cm']:.1f} cm   closing axis {e['closing_deg']:.0f}°   approach {e['approach_deg']:.0f}°   motion {motion}"
    )
    axes[0].set_title(f"D · front   |   {txt}", loc="left", fontsize=8, color=INK)
    axes[1].legend(fontsize=6.5, loc="lower right", frameon=True)
