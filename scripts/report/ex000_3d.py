"""Interactive 3D figures of the running example (plotly): the truth map (S1-1), the category map on the mug (S4-1), route B (S5-2)
and route A (S5-3), all drawn from the files of `ex000_data`. Base frame, metres. Each function returns a figure; the build script
exports the static PNG with headless Chrome.
"""

from __future__ import annotations

import ex000_data as X
import numpy as np
import plotly.graph_objects as go
from ex000_style import CAND, GRIPPER, MODEL, PLAN, TRUTH

HALF = 0.115  # half-width (m) of the box around the mug that is drawn
EYE = {"x": -0.8, "y": -1.05, "z": 0.55}


def _rgb(c) -> list[str]:
    return [f"rgb({r},{g},{b})" for r, g, b in c]


def _box(points: np.ndarray, centre: np.ndarray, half: float = HALF) -> np.ndarray:
    """Points within `half` of the mug in x and y and from 6 cm below to 12 cm above its centre."""
    return (
        (np.abs(points[:, :2] - centre[:2]) <= half).all(1)
        & (points[:, 2] >= centre[2] - 0.08)
        & (points[:, 2] <= centre[2] + 0.1)
    )


def cloud_traces(centre: np.ndarray, size: float = 2.2) -> list[go.Scatter3d]:
    """Observed points of both depth views around the mug: the scene in muted colour, the mug in its own."""
    out = []
    for mask, name, sz, op in (
        (False, "observed scene (both depth views)", size, 0.55),
        (True, "target mug points", size + 1.2, 1.0),
    ):
        p, c = zip(*[X.lift_view(v, mask) for v in range(2)], strict=True)
        p, c = np.concatenate(p), np.concatenate(c)
        keep = _box(p, centre)
        if not mask:  # the mug is drawn separately; fade the rest
            c = (0.55 * c + 0.45 * 235).astype(int)
        else:  # the mug in grey, so that red is only ever the map
            c = np.repeat(c.mean(1, keepdims=True) * 0.75 + 20, 3, axis=1).astype(int)
        out.append(
            go.Scatter3d(
                x=p[keep, 0],
                y=p[keep, 1],
                z=p[keep, 2],
                mode="markers",
                name=name,
                marker={"size": sz, "color": _rgb(c[keep]), "opacity": op},
                hoverinfo="skip",
            )
        )
    return out


def _pt(p, name, color, symbol, size, line=None) -> go.Scatter3d:
    p = np.asarray(p, float)
    marker = {"size": size, "color": color, "symbol": symbol}
    if line:
        marker["line"] = line
    return go.Scatter3d(x=[p[0]], y=[p[1]], z=[p[2]], mode="markers", name=name, marker=marker, hoverinfo="name")


def _layout(fig: go.Figure, title: str, sub: str) -> go.Figure:
    fig.update_layout(
        title={"text": f"<b>{title}</b><br><sup>{sub}</sup>", "x": 0.01},
        scene={
            "aspectmode": "data",
            "camera": {"eye": EYE},
            **{
                f"{a}axis": {"title": {"text": t, "font": {"size": 17}}, "tickfont": {"size": 14}, "nticks": 4}
                for a, t in (("x", "x forward (m)"), ("y", "y left (m)"), ("z", "z up (m)"))
            },
        },
        legend={"x": 0.0, "y": 0.0, "orientation": "h", "font": {"size": 17}, "bgcolor": "rgba(250,248,245,0.85)"},
        margin={"l": 0, "r": 0, "t": 80, "b": 0},
        height=720,
        paper_bgcolor="#faf8f5",
    )
    return fig


def truth_map_figure() -> go.Figure:
    """S1-1: the truth map (16 x 16 cells + offset + contact depth) lifted to 3D, its decoded contact and the true one."""
    views, cands = X.truth_map()
    cells, score = X.map_cells(views, 0.05)
    centre = X.mug_centre()
    fig = go.Figure(cloud_traces(centre))
    fig.add_trace(go.Scatter3d(x=cells[:, 0], y=cells[:, 1], z=cells[:, 2], mode="markers", name=f"map cells with score > 0.05 ({len(cells)} of 2 x 196)",
                               marker={"size": 8, "color": score, "colorscale": "Reds", "cmin": 0.0, "cmax": 1.0, "colorbar": {"title": "score", "len": 0.45, "x": 0.98}}, hoverinfo="skip"))  # fmt: skip
    fig.add_trace(
        _pt(cands[0].point, f"decoded contact ({X.err_cm(cands[0].point):.1f} cm from truth)", MODEL, "x", 11)
    )
    fig.add_trace(_pt(X.truth_point(), "true contact", TRUTH, "diamond", 9, {"color": "black", "width": 2}))
    return _layout(
        fig,
        "S1-1: the truth map in 3D",
        "M_tall_thin #0: 16 x 16 cells per view lifted with the stored contact depth; decoding the map returns the contact point",
    )


def _frame_arrows(fig: go.Figure) -> None:
    f = X.frame()
    o, axes = np.asarray(f["frame_origin_base"], float), np.asarray(f["frame_axes_base"], float)
    for row, name, col in ((0, "category x (towards the handle)", PLAN), (2, "category z (up)", "#5b5b5b")):
        tip = o + 0.05 * axes[row]
        fig.add_trace(
            go.Scatter3d(
                x=[o[0], tip[0]],
                y=[o[1], tip[1]],
                z=[o[2], tip[2]],
                mode="lines",
                name=name,
                line={"color": col, "width": 8},
                hoverinfo="name",
            )
        )


def category_map_figure() -> go.Figure:
    """S4-1: the category label carried onto this mug: mug points coloured by the label field, the category frame, the contact."""
    centre = X.mug_centre()
    p = np.concatenate([X.lift_view(v, True)[0] for v in range(2)])
    d = np.linalg.norm(p - X.truth_point(), axis=1)
    field = np.exp(-0.5 * (d / 0.02) ** 2)
    fig = go.Figure(cloud_traces(centre)[:1])
    fig.add_trace(go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode="markers", name="mug points coloured by the label field (sigma 2 cm)",
                               marker={"size": 4.5, "color": field, "colorscale": "Reds", "cmin": 0, "cmax": 1, "colorbar": {"title": "label", "len": 0.45, "x": 0.98}}, hoverinfo="skip"))  # fmt: skip
    _frame_arrows(fig)
    fig.add_trace(
        _pt(
            X.truth_point(),
            "category contact carried to this mug",
            TRUTH,
            "diamond",
            10,
            {"color": "black", "width": 2},
        )
    )
    return _layout(
        fig,
        "S4-1: the category map carried onto this mug",
        "the source mugs' contacts live in a shared category frame (handle along +x); the nearest-point carry puts the field on this instance",
    )


def route_b_figure() -> go.Figure:
    """S5-2: depth-only registration: fitted body, handle direction, the point it reads, B-oracle, the true contact."""
    info = X.pred("b_geo")["info"]
    cx, cy = info["centre_xy"]
    r, h, z0 = info["radius_m"], info["height_m"], info["z_table"]
    th = np.linspace(0, 2 * np.pi, 120)
    centre = X.mug_centre()
    fig = go.Figure(cloud_traces(centre))
    for z, nm in ((z0, "fitted body, bottom"), (z0 + h, "fitted body, top")):
        fig.add_trace(
            go.Scatter3d(
                x=cx + r * np.cos(th),
                y=cy + r * np.sin(th),
                z=np.full_like(th, z),
                mode="lines",
                name=nm,
                line={"color": PLAN, "width": 6},
                showlegend=z == z0,
                legendgroup="fit",
            )
        )
    for a in th[::15]:  # vertical lines of the fitted cylinder
        fig.add_trace(
            go.Scatter3d(
                x=[cx + r * np.cos(a)] * 2,
                y=[cy + r * np.sin(a)] * 2,
                z=[z0, z0 + h],
                mode="lines",
                line={"color": PLAN, "width": 2},
                showlegend=False,
                hoverinfo="skip",
            )
        )
    az = info["azimuth_rad"]
    tip = np.array([cx + (r + 0.07) * np.cos(az), cy + (r + 0.07) * np.sin(az), z0 + 0.4 * h])
    fig.add_trace(
        go.Scatter3d(
            x=[cx, tip[0]],
            y=[cy, tip[1]],
            z=[z0 + 0.4 * h] * 2,
            mode="lines",
            name="fitted handle direction",
            line={"color": PLAN, "width": 12},
        )
    )
    fig.add_trace(
        _pt(
            X.pred_point("b_oracle"),
            f"B-oracle ({X.err_cm(X.pred_point('b_oracle')):.1f} cm)",
            GRIPPER,
            "diamond-open",
            9,
            {"width": 3},
        )
    )
    fig.add_trace(
        _pt(
            X.pred_point("b_geo"),
            f"B-geo read-out ({X.err_cm(X.pred_point('b_geo')):.1f} cm from truth)",
            MODEL,
            "x",
            11,
        )
    )
    fig.add_trace(_pt(X.truth_point(), "true contact", TRUTH, "diamond", 9, {"color": "black", "width": 2}))
    return _layout(
        fig,
        "S5-2 route B: the category map registered on the observed mug",
        f"depth maps only: body fitted by RANSAC (radius {100 * r:.1f} cm, height {100 * h:.1f} cm), handle azimuth {np.degrees(az):.0f} deg, {info['handle_points']} handle points",
    )


def route_a_figure() -> go.Figure:
    """S5-3: the point head's probability on every input point, the highest point and the true contact."""
    a = X.route_a()
    centre = X.mug_centre()
    keep = _box(a["xyz"], centre, 0.16)
    xyz, prob = a["xyz"][keep], a["prob"][keep]
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers", name="input points (16384 in all), coloured by the head's score",
                               marker={"size": 3.2, "color": prob, "colorscale": "Viridis", "cmin": 0, "cmax": 0.3, "colorbar": {"title": "score", "len": 0.45, "x": 0.98}}, hoverinfo="skip"))  # fmt: skip
    top = int(np.argmax(a["prob"]))
    mug = cloud_traces(centre)[1]
    mug.update(name="target mug points (observed)", marker={"size": 2.5, "color": "#9a9a9a", "opacity": 0.5})
    fig.add_trace(mug)
    fig.add_trace(
        _pt(
            a["xyz"][top],
            f"highest score {a['prob'][top]:.2f} ({100 * np.linalg.norm(a['xyz'][top] - X.truth_point()):.1f} cm from truth)",
            CAND,
            "circle-open",
            12,
            {"width": 4},
        )
    )
    fig.add_trace(_pt(X.truth_point(), "true contact", TRUTH, "diamond", 9, {"color": "black", "width": 2}))
    fig.update_layout(coloraxis_showscale=False)
    return _layout(
        fig,
        "S5-3 route A: the point head's score on the example",
        "candidates need a score of at least 0.30; the colour scale ends there. No point reaches it, so the frame has no record",
    )


R0_DIR = X.ROOT / "report/media/2026-12-09_affordance_R0_review/bundle/episodes"
R0_EPISODE = "CoffeeSetupMug_853650568"  # R0 has no tall-thin mug; this is the first mug of `typical.png`


def r0_figure() -> go.Figure:
    """S3-2 + R0: the learned 16 x 16 map of the S3-2 head in 3D on an R0 mug (tracked R0 bundle; not the running example)."""
    import viz3d_review as V

    fig = V.r0_map_figure(R0_DIR / R0_EPISODE, "R0: the learned map and the contact it selects (CoffeeSetupMug)")
    fig.update_layout(height=720, legend={"font": {"size": 15}, "y": -0.02}, paper_bgcolor="#faf8f5")
    fig.update_scenes(camera_eye={"x": -0.95, "y": -0.5, "z": 0.55})
    return fig
