"""Figure 4: the scene as a point cloud in the robot base frame (simulator depth lifted with the cameras), the true
contact with its closing line and approach, and what the three heads decode (every candidate, size = confidence).
Static views for the report and, optionally, one interactive HTML (plotly)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from affordance_vla.affordance.lift import lift_depth
from affordance_vla.viz.bundle import HEADS, Frame
from affordance_vla.viz.style import HEAD_COLOR, HEAD_LABEL, INK, TRUTH

VIEWPOINTS = {"oblique": (24, -58), "top-down": (88, -90), "side": (4, -90)}  # (elevation, azimuth) in degrees
BOX_M = 0.5  # half-width of the cube around the true contact that is drawn
CLOSING_HALF_M, APPROACH_M = 0.05, 0.09


def point_cloud(
    frame: Frame, centre: np.ndarray, box_m: float = BOX_M, stride: int = 1
) -> tuple[np.ndarray, np.ndarray]:
    """(N, 3) base-frame points and colours of both views inside the cube of half-width `box_m` around `centre`."""
    pts, cols = [], []
    for v, cam in enumerate(frame.cameras):
        p = lift_depth(cam, frame.arrays["depth_px"][v].astype(np.float32))[::stride, ::stride].reshape(-1, 3)
        c = frame.rgb[v][::stride, ::stride].reshape(-1, 3) / 255.0
        ok = np.isfinite(p).all(1) & (np.abs(p - centre) <= box_m).all(1)
        pts.append(p[ok])
        cols.append(c[ok])
    return np.concatenate(pts), np.concatenate(cols)


def head_candidates(frame: Frame, seed: int = 0) -> dict[str, list]:
    return {h: frame.decode(h, seed)[0] for h in HEADS}


def _record(ax, p, line, appr, color, lw=2.6, size=70, label=None):
    p, line, appr = (np.asarray(x, float) for x in (p, line, appr))
    a, b = p - CLOSING_HALF_M * line, p + CLOSING_HALF_M * line
    ax.plot(*zip(a, b), color=color, lw=lw, solid_capstyle="round", zorder=10)
    ax.quiver(*p, *(APPROACH_M * appr), color=color, lw=lw * 0.6, arrow_length_ratio=0.35, zorder=10)
    ax.scatter(*p, s=size, color=color, edgecolors="white", linewidths=1.0, depthshade=False, zorder=11, label=label)


def scene_figure(frame: Frame, seed: int = 0, views: dict | None = None, box_m: float = BOX_M):
    views = views or VIEWPOINTS
    g = frame.demo_grasp
    centre = np.asarray(g.point, float)
    pts, cols = point_cloud(frame, centre, box_m)
    cands = head_candidates(frame, seed)
    fig = plt.figure(figsize=(4.9 * len(views), 5.6))
    for k, (name, (elev, azim)) in enumerate(views.items()):
        ax = fig.add_subplot(1, len(views), k + 1, projection="3d")
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=cols, s=2.4, depthshade=False, linewidths=0, alpha=0.9)
        _record(ax, g.point, g.closing, g.approach, TRUTH, lw=3.2, size=130, label="truth")
        for head in HEADS:
            inside = [c for c in cands[head] if (np.abs(c.point - centre) <= box_m).all()]
            for c in inside:
                _record(ax, c.point, c.closing, c.approach, HEAD_COLOR[head], lw=1.4, size=18 + 160 * c.confidence**2)
        ax.set_xlim(centre[0] - box_m, centre[0] + box_m)
        ax.set_ylim(centre[1] - box_m, centre[1] + box_m)
        ax.set_zlim(centre[2] - box_m, centre[2] + box_m)
        ax.set_box_aspect((1, 1, 1))
        ax.set_proj_type("ortho")
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(name, loc="left", fontsize=9.5)
        ax.set_xlabel("x forward (m)", fontsize=7, labelpad=-4)
        ax.set_ylabel("y left (m)", fontsize=7, labelpad=-4)
        ax.set_zlabel("z up (m)", fontsize=7, labelpad=-4)
        ax.tick_params(labelsize=6.5, pad=-3)
        if name == "top-down":
            ax.set_zticks([])
            ax.set_zlabel("")
        if name == "side":
            ax.set_yticks([])
            ax.set_ylabel("")
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.pane.set_facecolor((1, 1, 1, 0.0))
            axis.pane.set_edgecolor("#d8d4cb")
    handles = [plt.Line2D([], [], color=TRUTH, marker="o", lw=3, label="truth")] + [
        plt.Line2D(
            [], [], color=HEAD_COLOR[h], marker="o", lw=1.6, label=f"{HEAD_LABEL[h]} ({len(cands[h])} candidates)"
        )
        for h in HEADS
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=8.5)
    out = sum(1 for h in HEADS for c in cands[h] if not (np.abs(c.point - centre) <= box_m).all())
    fig.suptitle(
        f'{frame.meta["sample"]}  ·  "{frame.lang}"  ·  base frame, cube of {2 * box_m:.1f} m around the true contact; '
        f"dot size = confidence; segment = closing line, arrow = approach"
        f"{f'; {out} candidates lie outside the cube' if out else ''}",
        x=0.01,
        ha="left",
        y=0.97,
        fontsize=9,
        color=INK,
    )
    fig.subplots_adjust(left=0.0, right=1.0, top=0.9, bottom=0.08, wspace=0.0)
    return fig


def scene_html(frame: Frame, path, seed: int = 0, box_m: float = BOX_M) -> None:
    """The same scene as an interactive plotly figure (drag to rotate); plotly.js is embedded (self-contained file)."""
    import plotly.graph_objects as go

    g = frame.demo_grasp
    centre = np.asarray(g.point, float)
    pts, cols = point_cloud(frame, centre, box_m, stride=2)
    rgb = [f"rgb({int(r * 255)},{int(gg * 255)},{int(b * 255)})" for r, gg, b in cols]
    fig = go.Figure(
        go.Scatter3d(
            x=pts[:, 0],
            y=pts[:, 1],
            z=pts[:, 2],
            mode="markers",
            marker={"size": 1.6, "color": rgb, "opacity": 0.6},
            name="scene (depth)",
            hoverinfo="skip",
        )
    )

    def add(p, line, appr, color, name, size, conf=None):
        p, line, appr = (np.asarray(x, float) for x in (p, line, appr))
        a, b = p - CLOSING_HALF_M * line, p + CLOSING_HALF_M * line
        tip = p + APPROACH_M * appr
        txt = name if conf is None else f"{name}, confidence {conf:.2f}"
        fig.add_trace(
            go.Scatter3d(
                x=[a[0], b[0], None, p[0], tip[0]],
                y=[a[1], b[1], None, p[1], tip[1]],
                z=[a[2], b[2], None, p[2], tip[2]],
                mode="lines",
                line={"color": color, "width": 5},
                name=name,
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter3d(
                x=[p[0]],
                y=[p[1]],
                z=[p[2]],
                mode="markers",
                name=name,
                text=[txt],
                hoverinfo="text",
                marker={"size": size, "color": color, "line": {"color": "white", "width": 1}},
            )
        )

    add(g.point, g.closing, g.approach, TRUTH, "truth", 8)
    for head, cs in head_candidates(frame, seed).items():
        for i, c in enumerate(cs):
            if (np.abs(c.point - centre) <= box_m).all():
                add(
                    c.point,
                    c.closing,
                    c.approach,
                    HEAD_COLOR[head],
                    f"{HEAD_LABEL[head]} #{i}",
                    3 + 9 * c.confidence,
                    c.confidence,
                )
    fig.update_layout(
        scene={
            "aspectmode": "cube",
            "xaxis_title": "x forward (m)",
            "yaxis_title": "y left (m)",
            "zaxis_title": "z up (m)",
        },
        margin={"l": 0, "r": 0, "t": 30, "b": 0},
        title=f'{frame.meta["sample"]}: "{frame.lang}"',
        showlegend=False,
    )
    fig.write_html(str(path), include_plotlyjs=True)
