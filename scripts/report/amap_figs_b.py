"""Figures 3 and 4 of the affordance-map report: the map from observation only (depth -> map), and the map across locations.

Figure 3 re-draws example `M_tall_thin` #000 (EXPERIMENTS.md section 28, route B) with the template pasted on the observed points; the
paste uses the frame the registration builds from the depth maps (`register_frame` of `affordance_vla/affordance/category_register_pred.py`,
re-implemented in `paste_frame` below) and reproduces the stored read-out point to 0.0 mm. Figure 4 uses the 60 stored read-outs per cell.
"""

from __future__ import annotations

import amap_data as D
import amap_figs as F
import ex000_data as X
import numpy as np
import plotly.graph_objects as go
from ex000_style import GRIPPER, MODEL, PLAN, TRUTH

HANDLE_X_MIN, HANDLE_Y_ABS = 1.05, 0.6  # the read-out only looks at this part of the category frame (ReadConfig)
RADIUS_RATIO, ORIGIN_DZ_M = 0.99, -0.002  # FrameCalibration of the registration


def paste_frame(info: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Origin, rotation rows and scale of the category frame fitted to the depth maps (`info` of the stored prediction)."""
    az, up = info["azimuth_rad"], np.array([0.0, 0.0, 1.0])
    x = np.array([np.cos(az), np.sin(az), 0.0])
    origin = np.array([*info["centre_xy"], info["z_table"] + ORIGIN_DZ_M])
    scale = np.array([1 / (info["radius_m"] * RADIUS_RATIO)] * 2 + [1 / info["height_m"]])
    return origin, np.stack([x, np.cross(up, x), up]), scale


def pasted_scores(points: np.ndarray, info: dict) -> tuple[np.ndarray, np.ndarray]:
    """Template score of observed points (base frame) and the mask of the handle region the read-out searches."""
    origin, rot, scale = paste_frame(info)
    cat = ((points - origin) @ rot.T) * scale
    handle = (cat[:, 0] > HANDLE_X_MIN) & (np.abs(cat[:, 1]) < HANDLE_Y_ABS)
    return D.carry_score(D.load_template(), cat), handle


def _cylinder(info: dict) -> list[go.Scatter3d]:
    cx, cy = info["centre_xy"]
    r, h, z0 = info["radius_m"], info["height_m"], info["z_table"]
    th = np.linspace(0, 2 * np.pi, 120)
    out = [go.Scatter3d(x=cx + r * np.cos(th), y=cy + r * np.sin(th), z=np.full_like(th, z), mode="lines", name="fitted mug body",
                        showlegend=bool(z == z0), legendgroup="fit", line={"color": PLAN, "width": 6}, hoverinfo="skip") for z in (z0, z0 + h)]  # fmt: skip
    az = info["azimuth_rad"]
    tip = np.array([cx + (r + 0.06) * np.cos(az), cy + (r + 0.06) * np.sin(az), z0 + 0.45 * h])
    out.append(F.segment([cx, cy, z0 + 0.45 * h], tip, "fitted handle direction", PLAN, 12))
    return out


def scene_cloud(info: dict, half: float = 0.075) -> go.Scatter3d:
    """The observed points of both depth maps around the fitted mug (the counter and anything else in the box), in muted colour."""
    p = np.concatenate([X.lift_view(v)[0] for v in range(2)])
    cx, cy = info["centre_xy"]
    z0 = info["z_table"]
    keep = (np.abs(p[:, 0] - cx) <= half) & (np.abs(p[:, 1] - cy) <= half) & (p[:, 2] >= z0 - 0.01) & (p[:, 2] <= z0 + info["height_m"] + 0.02)
    return F.points(p[keep], "observed scene (two depth maps)", "#cfc9bf", 2.2)


def fig_from_depth() -> go.Figure:
    """Figure 3: two depth maps -> object points -> fitted body and handle -> template pasted -> contact read out."""
    info = X.pred("b_geo")["info"]
    mug = np.concatenate([X.lift_view(v, True)[0] for v in range(2)])
    score, handle = pasted_scores(mug, info)
    fig = go.Figure([scene_cloud(info)])
    body = F.points(mug[~handle], "observed mug points outside the handle region", "#8f8a82", 3.6)
    fig.add_trace(body)
    hot = np.flatnonzero(handle)
    hot = hot[np.argsort(score[hot])]
    fig.add_trace(F.score_cloud(mug[hot], score[hot], "template pasted on the handle region", 7.0, cmax=0.7))
    for tr in _cylinder(info):
        fig.add_trace(tr)
    rec = X.pred("b_geo")["record"]["grasps"][0]
    point = np.asarray(rec["point"], float)
    fig.add_trace(F.closing_line(point, rec["closing"], 0.03))
    for tr in F.approach_arrow(point, rec["approach"], 0.05):
        fig.add_trace(tr)
    fig.add_trace(F.points(point, f"contact read from the map ({X.err_cm(point):.1f} cm from the true one)", MODEL, 11, "x"))
    fig.add_trace(F.points(X.truth_point(), "true contact", TRUTH, 9, "diamond", {"color": "black", "width": 2}))
    return F.layout(fig, "Figure 3. From observation only: two depth maps give the map on an unseen mug",
                    "example M_tall_thin #000, base frame in metres; the instance, its pose and the label are not inputs (blind check: 120 frames, predictions identical)",
                    "m", {"x": -0.55, "y": -0.95, "z": 0.55}, 800)  # fmt: skip


# ------------------------------------------------------------------ figure 4: across locations

CLASS_COLOR = {"hit": TRUTH, "offset": GRIPPER, "wrong": MODEL}
CLASS_NAME = {"hit": "hit (<= 3 cm)", "offset": "offset (3-10 cm)", "wrong": "wrong or no answer (> 10 cm)"}


def fig_across_locations(cell: str = "M_tall_thin") -> go.Figure:
    """Figure 4: 60 frames of different scenes and placements. Left: where the read-outs are in the robot's frame. Right: the same
    points in each mug's own frame (the registration's frame of the truth), where the true contacts coincide."""
    rows = D.load_readouts(cell)
    fig = go.Figure()
    for side, scene in (("base", "scene"), ("object", "scene2")):
        move = (lambda r, p: np.asarray(p)) if side == "base" else D.to_object_frame
        truth_xyz = np.array([move(r, r["truth"]) for r in rows])
        fig.add_trace(go.Scatter3d(x=truth_xyz[:, 0], y=truth_xyz[:, 1], z=truth_xyz[:, 2], mode="markers", scene=scene, name="true contact",
                                   showlegend=side == "base", marker={"size": 6, "color": TRUTH, "symbol": "diamond", "line": {"color": "black", "width": 1}}))  # fmt: skip
        for cls in CLASS_COLOR:
            sel = [(r, r["point"]) for r in rows if r["point"] is not None and D.classify(r)[0] == cls]
            if not sel:
                continue
            xyz = np.array([move(r, p) for r, p in sel])
            fig.add_trace(go.Scatter3d(x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers", scene=scene, name=CLASS_NAME[cls],
                                       showlegend=side == "base", marker={"size": 4.5, "color": CLASS_COLOR[cls], "symbol": "x" if cls != "hit" else "circle"}))  # fmt: skip
    c = D.counts(rows)
    base_t = np.array([r["truth"] for r in rows])
    obj_t = np.array([D.to_object_frame(r, r["truth"]) for r in rows])
    spread = f"true contacts spread over {100 * np.ptp(base_t[:, 0]):.0f} x {100 * np.ptp(base_t[:, 1]):.0f} cm in the robot frame, std {100 * obj_t.std(0).max():.1f} cm or less per axis in the mug's frame"
    scale = np.mean([r["scale"] for r in rows], axis=0)
    rad, hgt = 1 / scale[0], 1 / scale[2]
    th = np.linspace(0, 2 * np.pi, 80)
    for z, nm in ((0.0, "mean mug body"), (hgt, "mean mug body")):
        fig.add_trace(go.Scatter3d(x=rad * np.cos(th), y=rad * np.sin(th), z=np.full_like(th, z), mode="lines", scene="scene2", name=nm,
                                   showlegend=bool(z == 0.0), line={"color": "#9a948a", "width": 5}, hoverinfo="skip"))  # fmt: skip
    fig.add_annotation(text=spread, x=0.5, y=1.0, xref="paper", yref="paper", showarrow=False, font={"size": 17, "color": "#1f2430"}, yanchor="bottom", yshift=-4)
    base_axis = {"showbackground": False, "gridcolor": "#e4e0d8", "tickfont": {"size": 13}, "nticks": 4}
    fig.update_layout(
        title={"text": f"<b>Figure 4. Across locations: the map follows the object, not the place</b><br><sup>{cell}: 60 frames, other scenes and placements; "
                       f"hit {c['hit']} / offset {c['offset']} / wrong {c['wrong']}. Left: robot frame (m). Right: each mug's own frame (m)</sup>", "x": 0.01},  # fmt: skip
        scene={"domain": {"x": [0, 0.5]}, "aspectmode": "data", "camera": {"eye": {"x": 1.5, "y": -2.3, "z": 1.7}},
               "xaxis": base_axis | {"title": "x (m)"}, "yaxis": base_axis | {"title": "y (m)"}, "zaxis": base_axis | {"title": "z (m)"}},  # fmt: skip
        scene2={"domain": {"x": [0.5, 1.0]}, "aspectmode": "data", "camera": {"eye": {"x": 1.9, "y": -1.6, "z": 0.9}},
                "xaxis": base_axis | {"title": "x towards handle (m)"}, "yaxis": base_axis | {"title": "y (m)"}, "zaxis": base_axis | {"title": "z up (m)"}},  # fmt: skip
        legend={"x": 0.0, "y": 0.0, "orientation": "h", "font": {"size": 15}, "bgcolor": "rgba(250,248,245,0.85)"},
        margin={"l": 0, "r": 0, "t": 140, "b": 40}, height=780, paper_bgcolor=F.PAPER,
    )  # fmt: skip
    return fig
