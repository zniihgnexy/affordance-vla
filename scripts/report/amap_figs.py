"""Figures 1 and 2 of the affordance-map report: the category template, and the template carried to six mugs (plotly, interactive 3D).

Colours: score field red (the map), closing line orange, approach arrow blue, true / labelled contact green. Each function returns a
plotly figure; `build_affordance_map_report.py` writes it as JSON and as a static PNG.
"""

from __future__ import annotations

import amap_data as D
import numpy as np
import plotly.graph_objects as go
from ex000_style import GRIPPER, PAPER, PLAN, TRUTH

GREY = "#b9b4ac"
CLOSING_COLOR = GRIPPER
EYE = {"x": 1.5, "y": -1.7, "z": 0.9}


def layout(fig: go.Figure, title: str, sub: str, units: str = "m", eye: dict | None = None, height: int = 780, axes: bool = True) -> go.Figure:
    axis = {"showbackground": False, "gridcolor": "#e4e0d8", "tickfont": {"size": 13}, "nticks": 4, "visible": axes}
    fig.update_layout(
        title={"text": f"<b>{title}</b><br><sup>{sub}</sup>", "x": 0.01},
        scene={"aspectmode": "data", "camera": {"eye": eye or EYE}, "xaxis": axis | {"title": f"x ({units})"},
               "yaxis": axis | {"title": f"y ({units})"}, "zaxis": axis | {"title": f"z ({units})"}},
        legend={"x": 0.0, "y": 0.0, "orientation": "h", "font": {"size": 15}, "bgcolor": "rgba(250,248,245,0.85)"},
        margin={"l": 0, "r": 0, "t": 90, "b": 0}, height=height, paper_bgcolor=PAPER,
    )  # fmt: skip
    if not axes:  # galleries: orthographic, so that the objects of a row have the same size
        fig.update_scenes(camera_projection_type="orthographic")
    return fig


def zoom(fig: go.Figure, eye: dict, x: list, y: list, z: list, height: int, width: int = 1100) -> go.Figure:
    """Perspective camera on tight ranges. An orthographic 3D scene is fitted to the shorter side of its canvas, so objects stay small; a
    perspective camera zooms. Used for rows of objects seen from the front (same depth, so the same size); the canvas is `width` x `height`
    CSS pixels and the PNG is rendered from it at a higher pixel ratio (`ex000_style.export_png`)."""
    fig.update_layout(width=width, height=height, margin={"l": 0, "r": 0, "t": 90, "b": 0})
    fig.update_scenes(camera_projection_type="perspective", camera_eye=eye, xaxis_range=x, yaxis_range=y, zaxis_range=z)
    return fig


def points(p, name, color, size, symbol="circle", line=None, text=None, mode="markers") -> go.Scatter3d:
    p = np.atleast_2d(np.asarray(p, float))
    marker = {"size": size, "color": color, "symbol": symbol}
    if line:
        marker["line"] = line
    return go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode=mode, name=name, marker=marker, text=text,
                        hoverinfo="name" if text is None else "text", textfont={"size": 15})  # fmt: skip


def segment(a, b, name, color, width=9, showlegend=True, group=None) -> go.Scatter3d:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return go.Scatter3d(x=[a[0], b[0]], y=[a[1], b[1]], z=[a[2], b[2]], mode="lines", name=name, line={"color": color, "width": width},
                        showlegend=showlegend, legendgroup=group or name, hoverinfo="name")  # fmt: skip


def closing_line(centre, axis, half, showlegend=True) -> go.Scatter3d:
    """The closing line: the axis along which the fingers close, drawn through the contact (its sign has no meaning)."""
    centre, axis = np.asarray(centre, float), np.asarray(axis, float)
    return segment(centre - half * axis, centre + half * axis, "closing axis (line)", CLOSING_COLOR, 10, showlegend, "closing")


def approach_arrow(contact, direction, length, showlegend=True) -> list[go.Scatter3d]:
    """The approach direction (palm to fingertips): a shaft that ends in a cone on the contact."""
    contact, d = np.asarray(contact, float), np.asarray(direction, float)
    d = d / np.linalg.norm(d)
    tail = contact - length * d
    shaft = segment(tail, contact - 0.18 * length * d, "approach direction", PLAN, 10, showlegend, "approach")
    cone = go.Cone(x=[contact[0]], y=[contact[1]], z=[contact[2]], u=[d[0]], v=[d[1]], w=[d[2]], anchor="tip", sizemode="absolute",
                   sizeref=0.13 * length, showscale=False, colorscale=[[0, PLAN], [1, PLAN]], hoverinfo="skip")  # fmt: skip
    return [shaft, cone]


SCORE_SCALE = [[0, "#fde4c4"], [0.35, "#fc9f5b"], [0.7, "#d7301f"], [1, "#6b0000"]]
SCORE_BAR = {"title": "map score", "len": 0.4, "x": 0.98, "thickness": 16, "tickfont": {"size": 13}}


def score_cloud(p, score, name, size=3.5, cmax=1.0) -> go.Scatter3d:
    return go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="markers", name=name, hoverinfo="skip",
                        marker={"size": size, "color": score, "colorscale": SCORE_SCALE, "cmin": 0.0, "cmax": cmax, "colorbar": SCORE_BAR})  # fmt: skip


NOMINAL_RADIUS_M, NOMINAL_HEIGHT_M = 0.040, 0.095  # a typical mug (the target mugs' median height is 9 cm): only to draw the template in metres


NOMINAL = np.array([NOMINAL_RADIUS_M, NOMINAL_RADIUS_M, NOMINAL_HEIGHT_M])


def to_metres(p: np.ndarray) -> np.ndarray:
    return np.asarray(p, float) * NOMINAL


def vector_to_metres(v: np.ndarray) -> np.ndarray:
    """A direction (approach) moves like a vector: v -> S^-1 v."""
    v = np.asarray(v, float) * NOMINAL
    return v / np.linalg.norm(v)


def axis_to_metres(v: np.ndarray) -> np.ndarray:
    """A closing line moves like a surface normal: d -> S d (`plan/category_frame.py`)."""
    v = np.asarray(v, float) / NOMINAL
    return v / np.linalg.norm(v)


def fig_template() -> go.Figure:
    """Figure 1: the category template `category:mug_handle` in the object's own frame, with its closing axis and approach direction."""
    t = D.load_template()
    peak = D.template_peak(t)
    p = to_metres(t.points)
    shape = np.arange(len(p)) < 3000  # the first source mug's surface, as the grey outline of the object
    scored = (t.score >= 0.04) & ~shape
    order = np.argsort(t.score[scored])
    fig = go.Figure([points(p[shape], "surface of one source mug", GREY, 1.8)])
    fig.data[0].marker.opacity = 0.45
    fig.add_trace(score_cloud(p[scored][order], t.score[scored][order], "template score on the 12 source mugs (103 grasps)", 3.4))
    contact = to_metres(peak["point"])
    fig.add_trace(closing_line(contact, axis_to_metres(peak["closing"]), 0.045))
    for tr in approach_arrow(contact, vector_to_metres(peak["approach"]), 0.09):
        fig.add_trace(tr)
    fig.add_trace(points(contact, "highest-scoring point (the contact)", TRUTH, 9, "diamond", {"color": "black", "width": 2}))
    return layout(fig, "Figure 1. The map: a score field on the object, with a closing axis and an approach direction",
                  "mug x grasp handle (category:mug_handle), object frame: origin at the base, x towards the handle, z up; drawn for a typical mug (r 4 cm, h 9.5 cm)",
                  "m", {"x": 1.45, "y": -0.75, "z": 0.6})  # fmt: skip


# ------------------------------------------------------------------ figure 2: the template carried to other mugs

COLS, GAP_X, ROW_Z = 3, 0.012, 0.135  # two rows of three, all at the same depth (the second row is above the first); each mug is turned so that its handle points to the camera (-y)
MUGS = ("mug_4", "mug_5", "tall_thin", "mug_7", "mug_8", "mug_9")  # the stretched (tall) mug is in the top row, which has room above it


def mug_landing_text(name: str, nums: dict) -> str:
    if name == "tall_thin":
        v = nums["s4_0_variants"]["M_tall_thin"]["pooled"]
        return f"<b>tall_thin</b> (stretched)<br>landing {v['landing']:.3f}<br>axis {v['axis_deg']:.1f} deg"
    v = nums["mug_handle_target_check"]["per_instance"][name]
    return f"<b>{name}</b><br>landing {v['landing']:.2f}<br>axis {v['axis_deg']:.1f} deg"


def fig_across_objects() -> go.Figure:
    """Figure 2: one template, six mugs it was not built from, in one scene (each turned so that its contact faces the camera)."""
    carried, nums = D.load_carried(), D.load_numbers()
    fig = go.Figure()
    frames = {}
    for name in MUGS:
        pts, contact = carried[name]["surface_base"].astype(float), np.asarray(carried[name]["contact"], float)
        rot, c0 = D.upright(pts, contact, -90.0)
        x = (pts - c0) @ rot.T
        frames[name] = (rot, c0, x[:, 0].min(), x[:, 0].max())
    for k, name in enumerate(MUGS):  # mugs of one row sit side by side, each as wide as it is, centred on the figure
        row, col = divmod(k, COLS)
        names = MUGS[row * COLS:(row + 1) * COLS]
        wid = [frames[n][3] - frames[n][2] for n in names]
        left = -(sum(wid) + GAP_X * (COLS - 1)) / 2 + sum(wid[:col]) + GAP_X * col
        d, first = carried[name], k == 0
        pts, contact = d["surface_base"].astype(float), np.asarray(d["contact"], float)
        rot, c0, xmin, _ = frames[name]
        shift = np.array([left - xmin, 0.0, (1 - row) * ROW_Z])
        floor = np.array([0, 0, pts[:, 2].min()])
        move = lambda p: (np.atleast_2d(p) - c0 - floor) @ rot.T + shift  # noqa: E731
        p, ct = move(pts), move(contact)[0]
        score = np.asarray(d["surface_score"], float)
        grey = points(p[score < 0.02], "surface, no demonstrated contact", GREY, 2.0)
        grey.marker.opacity, grey.showlegend = 0.4, first
        fig.add_trace(grey)
        hot = np.flatnonzero(score >= 0.02)
        hot = hot[np.argsort(score[hot])]
        sc = score_cloud(p[hot], score[hot], "carried map score", 4.4)
        sc.marker.showscale, sc.showlegend = first, first
        sc.marker.colorbar = {**SCORE_BAR, "orientation": "h", "len": 0.25, "x": 0.86, "y": 0.0, "yanchor": "bottom", "thickness": 10, "title": {"text": "map score", "side": "top"}}
        fig.add_trace(sc)
        fig.add_trace(closing_line(ct, rot @ np.asarray(d["closing"], float), 0.035, first))
        for tr in approach_arrow(ct, rot @ np.asarray(d["approach"], float), 0.06, first):
            fig.add_trace(tr)
        fig.add_trace(points(ct, "label contact", TRUTH, 7, "diamond", {"color": "black", "width": 2}))
        fig.data[-1].showlegend = first
        label = points([[shift[0] + (xmin + frames[name][3]) / 2, shift[1], shift[2] - (0.03 if row == 0 else 0.05)]], "", "rgba(0,0,0,0)", 1, text=[mug_landing_text(name, nums)], mode="text")
        label.showlegend = False
        fig.add_trace(label)
    layout(fig, "Figure 2. Across objects: the same template laid on six mugs it was not built from",
                  "five target mugs + one stretched mug, two rows of three; landing = share of held-out grasps whose contact lands on the map (pass line 0.8, axis 20 deg)",
                  "m", None, 1330, axes=False)  # fmt: skip
    return zoom(fig, {"x": 0.0, "y": -1.52, "z": 0.03}, [-0.19, 0.19], [-0.06, 0.06], [-0.075, 0.285], 1330)
