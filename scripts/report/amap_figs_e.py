"""Figures 8 and 9 of the affordance-map report (AFFO-81, sections 9 and 10): the rim template on five mug shapes, and the rim read from
depth. Plotly, interactive 3D. The rim template is `affordance_vla/affordance/mug_rim.py` (geometry only; no demonstration).
"""

from __future__ import annotations

import amap_data as D
import amap_figs as F
import amap_figs_b as B
import amap_figs_d as FD
import amap_rim as R
import ex000_data as X
import numpy as np
import plotly.graph_objects as go
from ex000_style import GRIPPER, MODEL, PLAN, TRUTH

from affordance_vla.affordance import mug_rim as rim
from affordance_vla.plan.category_frame import fit_frame

UP = np.array([0.0, 0.0, 1.0])
RIM_SCALE = [[0, "#e8dff5"], [0.5, "#9a6fd0"], [1, "#3b1a78"]]
RIM_BAR = {"title": "rim score", "len": 0.4, "x": 0.98, "thickness": 16, "tickfont": {"size": 13}}
SLOT_X, SLOT_Y = 0.20, 0.30  # 3 + 2 grid of Figure 8


def scaled_mug(scale: tuple[float, float, float]) -> dict:
    """Held-out mug `mug_4` (not one of the 12 that built the handle template) stretched in its own frame by `scale`, with its category frame,
    the carried rim template and the rim grasp; everything in metres, robot base frame."""
    d = D.load_carried()["mug_4"]
    pts = d["surface_base"].astype(float)
    f0 = fit_frame(pts, UP)
    S = np.asarray(scale)
    stretch = lambda p: f0.origin + (np.asarray(p, float) - f0.origin) * S  # noqa: E731
    p = stretch(pts)
    frame = fit_frame(p, UP)
    t = rim.rim_template()
    return {"points": p, "frame": frame, "score": rim.carried_rim_score(t, frame.point_to_category(p)), "grasp": rim.rim_grasp(p, frame, UP, t),
            "ring": frame.point_from_category(t.points), "ring_score": t.score, "handle_contact": stretch(d["contact"]),
            "height_m": 1 / frame.scale[2], "radius_m": 1 / frame.scale[0]}  # fmt: skip


def turn_to(frame, centre_to: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation about the vertical that puts the mug's handle direction on +x, and the mug's axis point (floor level) as the origin."""
    x = frame.rotation[0]
    a = -np.arctan2(x[1], x[0])
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]]), np.array([frame.origin[0], frame.origin[1], frame.origin[2]])


def fig_rim_shapes() -> go.Figure:
    """Figure 8: the rim template laid on five shapes in one scene; handle turned to the right; the handle template's contact for contrast."""
    fig = go.Figure()
    for k, (name, scale) in enumerate(R.shapes().items()):
        first = k == 0
        m = scaled_mug(scale)
        rot, o = turn_to(m["frame"], None)
        row, col = divmod(k, 3)
        n_in_row = 3 if row == 0 else 2
        shift = np.array([(col - (n_in_row - 1) / 2) * SLOT_X, (0.5 - row) * SLOT_Y, 0.0])
        move = lambda p: (np.atleast_2d(p) - o) @ rot.T + shift  # noqa: E731
        p, score = move(m["points"]), m["score"]
        grey = F.points(p[score <= 0.0], "mug surface", F.GREY, 2.0)
        grey.marker.opacity, grey.showlegend = 0.4, first
        fig.add_trace(grey)
        hot = np.flatnonzero(score > 0)
        hot = hot[np.argsort(score[hot])]
        sc = go.Scatter3d(x=p[hot, 0], y=p[hot, 1], z=p[hot, 2], mode="markers", name="rim score carried to the surface", hoverinfo="skip", showlegend=first,
                          marker={"size": 4.2, "color": score[hot], "colorscale": RIM_SCALE, "cmin": 0, "cmax": 1, "showscale": first, "colorbar": RIM_BAR})  # fmt: skip
        fig.add_trace(sc)
        ring = move(m["ring"])
        keep = m["ring_score"] > 0
        ringtr = F.points(ring[keep], "template ring (z = 1, radius 1)", "#3b1a78", 2.6)
        ringtr.showlegend, ringtr.legendgroup = first, "ring"
        fig.add_trace(ringtr)
        g = m["grasp"]
        ct = move(g["contact"])[0]
        fig.add_trace(F.closing_line(ct, rot @ g["closing"], 0.03, first))
        for tr in F.approach_arrow(ct, rot @ g["approach"], 0.035, first):
            fig.add_trace(tr)
        fig.add_trace(F.points(ct, "rim contact", TRUTH, 7, "diamond", {"color": "black", "width": 2}))
        fig.data[-1].showlegend = first
        hc = F.points(move(m["handle_contact"])[0], "handle template contact (for contrast)", GRIPPER, 7, "diamond", {"color": "black", "width": 2})
        hc.showlegend = first
        fig.add_trace(hc)
        lab = F.points([[shift[0], shift[1], 0.16]], "", "rgba(0,0,0,0)", 1, mode="text",
                       text=[f"<b>{name}</b> ({scale[0]:g}, {scale[1]:g}, {scale[2]:g})<br>rim radius {100 * m['radius_m']:.1f} cm<br>rim height {100 * m['height_m']:.1f} cm"])  # fmt: skip
        lab.showlegend = False
        fig.add_trace(lab)
    F.layout(fig, "Figure 8. Generalisation to shape: the rim template on tall, short, fat and thin mugs",
             "one mug (mug_4) stretched in its own frame (x, y, z factors in the labels), five shapes in metres in one scene, handle to the right<br>"
             "purple = rim template carried to the surface; orange diamond = where the handle template would grasp; no demonstration grasps the rim",
             "m", {"x": 0.0, "y": -0.9, "z": 0.6}, 1100, axes=False)  # fmt: skip
    fig.update_scenes(xaxis_range=[-0.25, 0.25], yaxis_range=[-0.22, 0.22], zaxis_range=[-0.01, 0.2])
    return fig


def _ring(centre_xy, z, r, n=160):
    th = np.linspace(0, 2 * np.pi, n)
    return np.stack([centre_xy[0] + r * np.cos(th), centre_xy[1] + r * np.sin(th), np.full(n, z)], axis=1)


def fig_rim_from_depth() -> go.Figure:
    """Figure 9: example `M_tall_thin` #000: the rim template pasted on the observed points with the frame fitted to two depth maps; fitted and
    true rim; the rim contact read from the map."""
    e, info = R.example_rim(), X.pred("b_geo")["info"]
    mug = np.concatenate([X.lift_view(v, True)[0] for v in range(2)])
    rot, scale, origin = e["rot"], e["scale"], e["origin"]
    cat = ((mug - origin) @ rot.T) * scale
    score = rim.carried_rim_score(rim.rim_template(), cat)
    fig = go.Figure([B.scene_cloud(info, 0.06)])
    fig.add_trace(F.points(mug[score <= 0], "observed mug points, no rim score", "#8f8a82", 3.6))
    hot = np.flatnonzero(score > 0)
    hot = hot[np.argsort(score[hot])]
    fig.add_trace(go.Scatter3d(x=mug[hot, 0], y=mug[hot, 1], z=mug[hot, 2], mode="markers", name="rim template pasted on the observed points", hoverinfo="skip",
                               marker={"size": 6.5, "color": score[hot], "colorscale": RIM_SCALE, "cmin": 0, "cmax": 1, "colorbar": RIM_BAR}))  # fmt: skip
    cx, cy = info["centre_xy"]
    fit_r, true_r = e["fit"], e["truth"]
    t_centre = e["t_origin"][:2]
    fig.add_trace(F.points(_ring((cx, cy), fit_r["height_m"], fit_r["radius_m"]), f"rim fitted to depth (height {fit_r['height_m']:.3f} m, radius {100 * fit_r['radius_m']:.2f} cm)", PLAN, 3.2))
    fig.data[-1].mode, fig.data[-1].line = "lines", {"color": PLAN, "width": 7}
    fig.add_trace(F.points(_ring(t_centre, true_r["height_m"], true_r["radius_m"]), "true rim (the true frame)", TRUTH, 3.2))
    fig.data[-1].mode, fig.data[-1].line = "lines", {"color": TRUTH, "width": 4, "dash": "dash"}
    c = e["contact"]
    radial = np.array([c[0] - cx, c[1] - cy, 0.0])
    fig.add_trace(F.closing_line(c, radial / np.linalg.norm(radial), 0.025))
    for tr in F.approach_arrow(c, np.array([0.0, 0.0, -1.0]), 0.045):
        fig.add_trace(tr)
    fig.add_trace(F.points(c, f"rim contact read from the map ({e['contact_err_cm']:.1f} cm from the true one)", MODEL, 11, "x"))
    fig.add_trace(F.points(e["truth_contact"], "true rim contact", TRUTH, 9, "diamond", {"color": "black", "width": 2}))
    F.layout(fig, "Figure 9. The rim from observation only: two depth maps give the rim ring and the contact",
             f"example M_tall_thin #000, metres in the robot frame; rim height error {e['height_err_cm']:+.3f} cm, rim radius error {e['radius_err_cm']:+.3f} cm (read minus true)<br>"
             "inputs: two depth maps and the template; not the instance, its pose or its label",
             "m", {"x": 0.55, "y": -1.0, "z": 0.5}, 800)  # fmt: skip
    fig.update_scenes(xaxis_range=[cx - 0.06, cx + 0.06], yaxis_range=[cy - 0.06, cy + 0.06], zaxis_range=[info["z_table"] - 0.01, fit_r["height_m"] + 0.03])
    return fig


def rim_grasp_frame(moment) -> tuple[np.ndarray, np.ndarray, float]:
    """(centre of the fingertips, rotation with columns closing / y / approach, opening in metres) of a grasp moment of the simulator."""
    site = np.asarray(moment["site_pose"], float)
    tips = np.asarray(moment["tips"], float)
    centre = tips.mean(0)
    rot = site[:3, :3]
    gap = float(np.linalg.norm(tips[0] - tips[1]))
    return centre, rot, max(gap - 2 * FD.FINGER_HALF_M[0], 0.002)
