"""Figures 6 and 7 of the affordance-map report (AFFO-81, section 8): where the demonstrated handle grasps touch the mug, and what the
gripper looks like at four of them. Plotly, interactive 3D; data from `amap_handle.py` (no simulator, no new experiment).
"""

from __future__ import annotations

import amap_data as D
import amap_figs as F
import amap_handle as H
import numpy as np
import plotly.graph_objects as go

LOWER_COLOR, UPPER_COLOR, BODY_COLOR, HAND_COLOR = "#1f7a8c", "#e0c98f", "#4a4a4a", "#9aa3b2"
HEIGHT_SCALE = [[0, "#1f7a8c"], [0.5, "#f1e3b3"], [1, "#b5532a"]]
GRID_DX, GRID_DY = 0.27, 0.34  # spacing of the 2 x 2 grid of Figure 7 (metres)
FINGER_HALF_M, FINGER_LEN_M = (0.006, 0.011), 0.058  # a Panda finger pad: half thickness (closing direction) and width, length along the approach
PALM_HALF_M, PALM_Z_M = (0.045, 0.02, 0.012), 0.07  # a simplified hand: half extents along closing, y, approach (the real one is 20 cm wide); centre this far behind the fingertips


def rot_z(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])


def box(centre, rot, half, color, name, showlegend=False, opacity=0.9) -> go.Mesh3d:
    """A box with centre `centre`, axes the columns of `rot` and half extents `half` (metres)."""
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * np.asarray(half)
    v = np.asarray(centre) + corners @ np.asarray(rot).T
    tri = [(0, 1, 3), (0, 3, 2), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 3, 7), (1, 7, 5)]
    i, j, k = zip(*tri)
    return go.Mesh3d(x=v[:, 0], y=v[:, 1], z=v[:, 2], i=i, j=j, k=k, color=color, opacity=opacity, name=name, showlegend=showlegend,
                     flatshading=True, hoverinfo="name", lighting={"ambient": 0.75, "diffuse": 0.5})  # fmt: skip


def gripper(centre, rot, opening_m, name="gripper (two fingers and the hand)", showlegend=False) -> list[go.Mesh3d]:
    """A Panda-like parallel gripper drawn at `centre` (the middle of the fingertips) with axes `rot` (columns: closing, y, approach):
    two finger pads that end at the fingertips, `opening_m` apart, and the hand behind them."""
    centre, rot = np.asarray(centre, float), np.asarray(rot, float)
    parts = []
    for k, side in enumerate((-1, 1)):
        offset = side * (opening_m / 2 + FINGER_HALF_M[0])
        c = centre + rot @ np.array([offset, 0.0, -FINGER_LEN_M / 2])
        parts.append(box(c, rot, (FINGER_HALF_M[0], FINGER_HALF_M[1], FINGER_LEN_M / 2), HAND_COLOR, name, showlegend and k == 0))
    parts.append(box(centre + rot @ np.array([0.0, 0.0, -PALM_Z_M]), rot, PALM_HALF_M, "#c7ccd6", name, False, 0.55))
    return parts


def fig_handle_contacts() -> go.Figure:
    """Figure 6: the contact points of the demonstrated grasps, in the category frame drawn for a typical mug, coloured by height on the handle."""
    d, n = H.load(), H.numbers()
    template = D.load_template()
    base = F.to_metres(template.points[:3000])  # the first source mug's surface, as the outline
    fig = go.Figure([F.points(base, "surface of one source mug", F.GREY, 1.8)])
    fig.data[0].marker.opacity = 0.4
    hand = H.handle_rows()
    pts = F.to_metres(np.array([r["contact_cat"] for r in hand]))
    t = np.array([H.height_on_handle(r) for r in hand])
    cloud = F.points(pts, "contact of a handle grasp", t, 6.5, line={"color": "black", "width": 1})
    cloud.marker.update(colorscale=HEIGHT_SCALE, cmin=0, cmax=1, showscale=True,
                        colorbar={"title": "height on the handle<br>(0 bottom, 1 top)", "len": 0.45, "x": 0.98, "thickness": 16, "tickfont": {"size": 13}})  # fmt: skip
    cloud.hoverinfo = "text"
    cloud.text = [f"{r['mug'].split('/')[-1]}, height on the handle {x:.2f}" for r, x in zip(hand, t)]
    fig.add_trace(cloud)
    body = [r for r in d["rows"] if not r["on_handle"]]
    fig.add_trace(F.points(F.to_metres(np.array([r["contact_cat"] for r in body])), f"contact on the body wall ({len(body)} grasps)", BODY_COLOR, 4.5, "x"))
    z_mid = F.NOMINAL_HEIGHT_M * n["z_handle_mid"]
    x0, x1, y0 = F.NOMINAL_RADIUS_M * 1.0, F.NOMINAL_RADIUS_M * 2.3, F.NOMINAL_RADIUS_M * 0.75
    plane = go.Mesh3d(x=[x0, x1, x1, x0], y=[-y0, -y0, y0, y0], z=[z_mid] * 4, i=[0, 0], j=[1, 2], k=[2, 3], color="#2f3b52", opacity=0.22,
                      name="middle of the handle", showlegend=True, hoverinfo="name")  # fmt: skip
    fig.add_trace(plane)
    F.layout(fig, "Figure 6. Where the demonstrations grasp: low on the handle",
                    f"{n['demo_grasps']} demonstrated grasps on {n['mugs']} mugs, in the template's frame (x towards the handle, z up) drawn on a typical mug (r 4 cm, h 9.5 cm)<br>"
                    f"{n['lower_half_count']} of {n['handle_grasps']} handle grasps ({100 * n['lower_half_share']:.0f} %) are in the lower half of the handle; the median is at {100 * n['t_median']:.0f} % of the handle's height",
                    "m", {"x": 0.0, "y": -2.0, "z": 0.2}, 800)  # fmt: skip
    fig.update_scenes(camera_projection_type="orthographic", xaxis_range=[-0.045, 0.1], yaxis_range=[-0.045, 0.045], zaxis_range=[0.0, 0.1], yaxis_showticklabels=False, yaxis_title="")
    return fig


def fig_four_demos() -> go.Figure:
    """Figure 7: the gripper at four demonstrated handle grasps, four mugs in one scene, handle to the right."""
    d, picks = H.load(), H.pick_four()
    fig, turn = go.Figure(), rot_z(0.0)
    for k, g in enumerate(picks):
        first = k == 0
        surf = d["surfaces"][g["mug"]].astype(float)
        shift = np.array([(k % 2 - 0.5) * GRID_DX, (0.5 - k // 2) * GRID_DY, 0.0])  # 2 x 2: the first two mugs at the back
        move = lambda p: np.atleast_2d(p) @ turn.T + shift  # noqa: E731
        handle = H.handle_mask_m(surf, g["body_radius_m"])
        lo, hi = (np.array(g["handle_z_range_cat"]) * g["body_height_m"])
        lower = handle & (surf[:, 2] < (lo + hi) / 2)
        upper = handle & ~lower
        for sel, color, name in ((~handle, F.GREY, "mug body"), (lower, LOWER_COLOR, "handle, lower half"), (upper, UPPER_COLOR, "handle, upper half")):
            tr = F.points(move(surf[sel]), name, color, 2.2 if color == F.GREY else 3.0)
            tr.marker.opacity, tr.showlegend, tr.legendgroup = (0.45 if color == F.GREY else 0.9), first, name
            fig.add_trace(tr)
        closing, approach = turn @ np.asarray(g["closing_m"]), turn @ np.asarray(g["approach_m"])
        centre = move(g["centre_m"])[0]
        width = g["hold_width_m"] or H.numbers()["hold_width_cm"][0] / 100
        rot = np.stack([closing / np.linalg.norm(closing), np.cross(approach, closing) / np.linalg.norm(np.cross(approach, closing)), approach / np.linalg.norm(approach)], axis=1)
        for mesh in gripper(centre, rot, width, showlegend=first):
            fig.add_trace(mesh)
        tips = np.array([centre - 0.5 * width * rot[:, 0], centre + 0.5 * width * rot[:, 0]])
        fig.add_trace(F.points(tips, "fingertips", "#d7301f", 7, "circle", {"color": "black", "width": 1}))
        fig.data[-1].showlegend, fig.data[-1].legendgroup = first, "fingertips"
        fig.add_trace(F.points(move(g["contact_m"])[0], "contact point on the surface", "#2e9d3a", 8, "diamond", {"color": "black", "width": 2}))
        fig.data[-1].showlegend, fig.data[-1].legendgroup = first, "contact"
        for tr in F.approach_arrow(centre, approach, 0.05, first):
            fig.add_trace(tr)
        label = F.points([[shift[0], shift[1] - 0.1, 0.0]], "", "rgba(0,0,0,0)", 1, text=[f"<b>{g['why']}</b><br>{g['mug'].split('/')[-1]}, height {g['t']:.2f}<br>fingers {100 * width:.1f} cm apart"], mode="text")
        label.showlegend = False
        fig.add_trace(label)
    F.layout(fig, "Figure 7. The gripper at four demonstrated handle grasps",
             "grasps of Figure 6 picked by a rule (lowest, median, highest on the handle; the median of another mug), handle to the right, seen from the side<br>"
             "simplified Panda-like hand (fingers and a narrower palm) at the demonstrated pose, fingers closed on the handle", "m", {"x": 0.0, "y": -1.4, "z": 1.05}, 1100, axes=False)  # fmt: skip
    fig.update_scenes(xaxis_range=[-0.25, 0.25], yaxis_range=[-0.32, 0.25], zaxis_range=[0.0, 0.2])
    return fig
