"""Interactive 3D views of the affordance map and of closed-loop episodes, for the weekly reviews
(first used in the week of 2026-12-07, `scripts/report/build_weekly_2026_12_07.py`).

Reads only files that are tracked in report/media/:
- R0 bundle (`2026-12-09_affordance_R0_review/bundle/episodes/<id>/`): two RGB-D views, K and T_base_cam,
  the 16 x 16 map layers of the S3-2 head, the decoded candidates and the true contact.
- R2 bundle (`2026-12-11_affordance_R2_review/bundle/episodes/<cell>_<i>/<group>/`): gripper path,
  object pose, plan queries.
Nothing is recomputed on a GPU; no new numbers are produced. All geometry is in metres.

Map cells are placed at (cell + in-cell offset, as a fraction of the cell) and lifted with the head's
contact depth `cdepth`; the decoder (`affordance_vla/affordance/decode.py`) averages a window of cells and
merges the views, so a decoded candidate is usually a few centimetres from the nearest single cell. On two
R0 episodes the true contact is 2.8 and 4.0 cm from the nearest lifted cell with the offset read as a
fraction, 6.5 and 6.2 cm with the offset read in pixels.

Standalone, from the repository root (opens the figure in the browser):
    PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH python -c "import sys; \
      sys.path.insert(0, 'scripts/report'); import viz3d_review as V; from pathlib import Path; \
      ep = Path('report/media/2026-12-09_affordance_R0_review/bundle/episodes/CoffeeSetupMug_853650568'); \
      V.r0_map_figure(ep, 'R0').show()"
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

TRUTH = "#1a9850"
MODEL = "#d73027"
CAND = "#8c8c8c"
GROUP_COLORS = {"C0": "#7f7f7f", "I-GT": "#4575b4", "K-GT": "#f28e2b", "K-Pred": "#d73027"}
SCORE_MIN = 0.3
GRID = 16


def _json(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as fh:
            return json.load(fh)
    return json.loads(path.read_text())


# ---------------------------------------------------------------- R0: the map in 3D


def _lift(K: np.ndarray, T: np.ndarray, u: np.ndarray, v: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Pixels (u, v) with z-depth along the optical axis -> base-frame points (OpenCV camera, T = T_base_cam)."""
    cam = np.stack([(u - K[0, 2]) / K[0, 0] * z, (v - K[1, 2]) / K[1, 1] * z, z], axis=-1)
    return cam @ T[:3, :3].T + T[:3, 3]


def load_r0(ep_dir: Path) -> dict:
    f = np.load(ep_dir / "frames.npz")
    m = np.load(ep_dir / "maps.npz")
    plan = _json(ep_dir / "plan.json.gz")
    R, t = np.asarray(f["s21_R"], float), np.asarray(f["s21_t"], float)
    truth = (np.asarray(f["gt_contact_world"], float) - t) @ R
    return {"f": f, "m": m, "plan": plan, "truth": truth, "lang": str(f["lang"]), "task": str(f["task"])}


def scene_cloud(ep: dict, centre: np.ndarray, half: float, max_points: int = 14000):
    f = ep["f"]
    pts, cols = [], []
    for view in range(2):
        depth = f["depth"][view].astype(np.float32)
        h, w = depth.shape
        v, u = np.mgrid[0:h, 0:w]
        z = np.where(depth > 0, depth, np.nan)
        p = _lift(np.asarray(f["K"][view], float), np.asarray(f["T"][view], float), u + 0.5, v + 0.5, z).reshape(-1, 3)
        c = f["rgb"][view].reshape(-1, 3)
        ok = np.isfinite(p).all(1) & (np.abs(p - centre) <= half).all(1)
        pts.append(p[ok])
        cols.append(c[ok])
    pts, cols = np.concatenate(pts), np.concatenate(cols)
    if len(pts) > max_points:
        keep = np.random.default_rng(0).choice(len(pts), max_points, replace=False)
        pts, cols = pts[keep], cols[keep]
    return pts, cols


def map_cells(ep: dict) -> tuple[np.ndarray, np.ndarray]:
    """Map cells with score > SCORE_MIN as 3D points: cell + in-cell offset, lifted with the contact depth."""
    f, m = ep["f"], ep["m"]
    out, score = [], []
    for view in range(2):
        size = f["rgb"][view].shape[0]
        cell = size / GRID
        ii, jj = np.nonzero(m["score"][view] > SCORE_MIN)
        u = (jj + m["offset"][view, 0, ii, jj]) * cell
        v = (ii + m["offset"][view, 1, ii, jj]) * cell
        z = m["cdepth"][view, ii, jj]
        out.append(_lift(np.asarray(f["K"][view], float), np.asarray(f["T"][view], float), u, v, z))
        score.append(m["score"][view, ii, jj])
    return np.concatenate(out), np.concatenate(score)


def _cloud_trace(pts, cols, name="scene (both depth views)"):
    rgb = [f"rgb({r},{g},{b})" for r, g, b in cols]
    return go.Scatter3d(
        x=pts[:, 0],
        y=pts[:, 1],
        z=pts[:, 2],
        mode="markers",
        name=name,
        marker={"size": 1.6, "color": rgb, "opacity": 0.85},
        hoverinfo="skip",
    )


def r0_map_figure(ep_dir: Path, title: str) -> go.Figure:
    ep = load_r0(ep_dir)
    cands = ep["plan"]["candidates"]
    chosen = ep["plan"]["chosen"]
    cpts = np.array([c["point_s21"] for c in cands]) if cands else np.zeros((0, 3))
    anchor = [ep["truth"]] + ([cpts[chosen]] if chosen is not None else [])
    centre = np.mean(anchor, axis=0)
    half = float(max(0.35, 0.6 * np.linalg.norm(anchor[0] - anchor[-1]) + 0.2))
    pts, cols = scene_cloud(ep, centre, half)
    cells, score = map_cells(ep)
    inside = (np.abs(cells - centre) <= half * 1.2).all(1)
    fig = go.Figure()
    fig.add_trace(_cloud_trace(pts, cols))
    fig.add_trace(
        go.Scatter3d(
            x=cells[inside, 0],
            y=cells[inside, 1],
            z=cells[inside, 2],
            mode="markers",
            name=f"map cells, score > {SCORE_MIN} (16 x 16 per view, lifted with the head's depth)",
            marker={
                "size": 5,
                "color": score[inside],
                "colorscale": "Reds",
                "cmin": SCORE_MIN,
                "cmax": 1.0,
                "colorbar": {"title": "score", "len": 0.5, "x": 1.0},
                "line": {"width": 0},
            },
            text=[f"score {s:.2f}" for s in score[inside]],
            hoverinfo="text",
        )
    )
    if len(cpts):
        others = [k for k in range(len(cpts)) if k != chosen]
        fig.add_trace(
            go.Scatter3d(
                x=cpts[others, 0],
                y=cpts[others, 1],
                z=cpts[others, 2],
                mode="markers",
                name="decoded candidates",
                marker={"size": 6, "color": CAND, "symbol": "circle-open", "line": {"width": 3}},
                text=[f"candidate {k}, conf {cands[k]['confidence']:.2f}" for k in others],
                hoverinfo="text",
            )
        )
        if chosen is not None:
            err = 100 * float(np.linalg.norm(cpts[chosen] - ep["truth"]))
            fig.add_trace(
                go.Scatter3d(
                    x=[cpts[chosen, 0]],
                    y=[cpts[chosen, 1]],
                    z=[cpts[chosen, 2]],
                    mode="markers",
                    name=f"selected contact (model), {err:.1f} cm from truth",
                    marker={"size": 11, "color": MODEL, "symbol": "x"},
                    hoverinfo="name",
                )
            )
    fig.add_trace(
        go.Scatter3d(
            x=[ep["truth"][0]],
            y=[ep["truth"][1]],
            z=[ep["truth"][2]],
            mode="markers",
            name="true contact",
            marker={"size": 10, "color": TRUTH, "symbol": "diamond", "line": {"color": "black", "width": 2}},
            hoverinfo="name",
        )
    )
    fig.update_layout(
        title={"text": f"{title}<br><sup>{ep['task']}: {ep['lang']}</sup>", "x": 0.01},
        scene={
            "aspectmode": "data",
            "xaxis_title": "x forward (m)",
            "yaxis_title": "y left (m)",
            "zaxis_title": "z up (m)",
            "camera": {"eye": {"x": -1.1, "y": -0.5, "z": 0.7}},
        },
        legend={"x": 0, "y": -0.02, "orientation": "h", "font": {"size": 10}},
        margin={"l": 0, "r": 0, "t": 60, "b": 0},
        height=620,
    )
    return fig


# ---------------------------------------------------------------- R2: the closed loop in 3D


def load_r2(ep_dir: Path) -> dict:
    out = {}
    for group in GROUP_COLORS:
        g = ep_dir / group
        if not g.exists():
            continue
        tr = np.load(g / "track.npz")
        q = json.loads((g / "plan_queries.json").read_text())
        out[group] = {
            "eef": tr["eef"],
            "opening": tr["opening"],
            "part": tr["part"],
            "q": q,
            "episode": json.loads((g / "episode.json").read_text()),
        }
    return out


def _truth_world(run: dict) -> np.ndarray | None:
    pq = run["q"].get("plan_queries") or []
    if pq and pq[0].get("contact_world") is not None:
        return np.asarray(pq[0]["contact_world"], float)
    start = run["q"].get("plan", {}).get("start") or {}
    return np.asarray(start["point_world"], float) if "point_world" in start else None


def r2_figure(ep_dir: Path, title: str) -> go.Figure:
    runs = load_r2(ep_dir)
    truth = next((_truth_world(r) for r in runs.values() if _truth_world(r) is not None), None)
    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.62, 0.38],
        specs=[[{"type": "scene"}, {"type": "xy"}]],
        subplot_titles=(
            "gripper paths in the world frame (same seed, four groups)",
            "distance from the gripper to the true contact",
        ),
    )
    for group, r in runs.items():
        eef, steps = r["eef"], np.arange(len(r["eef"]))
        ok = "success" if r["episode"]["success"] else "fail"
        plan = r["q"].get("plan") or {}
        fig.add_trace(
            go.Scatter3d(
                x=eef[:, 0],
                y=eef[:, 1],
                z=eef[:, 2],
                mode="lines",
                name=f"{group} ({ok})",
                legendgroup=group,
                line={"color": GROUP_COLORS[group], "width": 5},
                text=[f"{group} step {s}" for s in steps],
                hoverinfo="text",
            ),
            row=1,
            col=1,
        )
        fe = plan.get("first_event_step")
        if fe is not None and fe < len(eef):
            fig.add_trace(
                go.Scatter3d(
                    x=[eef[fe, 0]],
                    y=[eef[fe, 1]],
                    z=[eef[fe, 2]],
                    mode="markers",
                    showlegend=False,
                    legendgroup=group,
                    marker={
                        "size": 6,
                        "color": GROUP_COLORS[group],
                        "symbol": "circle",
                        "line": {"color": "black", "width": 2},
                    },
                    text=[f"{group}: first {plan.get('first_event', 'event')} at step {fe}"],
                    hoverinfo="text",
                ),
                row=1,
                col=1,
            )
        if truth is not None:
            dist = 100 * np.linalg.norm(eef - truth, axis=1)
            fig.add_trace(
                go.Scatter(
                    x=steps,
                    y=dist,
                    mode="lines",
                    name=group,
                    legendgroup=group,
                    showlegend=False,
                    line={"color": GROUP_COLORS[group], "width": 2},
                ),
                row=1,
                col=2,
            )
        if group == "K-Pred" and plan.get("pred_contact_world") is not None:
            p = np.asarray(plan["pred_contact_world"], float)
            err = 100 * float(np.linalg.norm(p - truth)) if truth is not None else float("nan")
            fig.add_trace(
                go.Scatter3d(
                    x=[p[0]],
                    y=[p[1]],
                    z=[p[2]],
                    mode="markers",
                    name=f"K-Pred map contact ({err:.1f} cm off)",
                    marker={"size": 8, "color": MODEL, "symbol": "x"},
                    hoverinfo="name",
                ),
                row=1,
                col=1,
            )
    first = next(iter(runs.values()))
    obj = first["part"][:, :3]
    fig.add_trace(
        go.Scatter3d(
            x=obj[:1, 0],
            y=obj[:1, 1],
            z=obj[:1, 2],
            mode="markers",
            name="target part at the start",
            marker={"size": 7, "color": "#5b5b5b", "symbol": "square"},
            hoverinfo="name",
        ),
        row=1,
        col=1,
    )
    if truth is not None:
        fig.add_trace(
            go.Scatter3d(
                x=[truth[0]],
                y=[truth[1]],
                z=[truth[2]],
                mode="markers",
                name="true contact (category record)",
                marker={"size": 9, "color": TRUTH, "symbol": "diamond"},
                hoverinfo="name",
            ),
            row=1,
            col=1,
        )
        horizon = max(len(r["eef"]) for r in runs.values())  # add_hline fails next to a 3D subplot in plotly 6
        fig.add_trace(
            go.Scatter(
                x=[0, horizon - 1],
                y=[5, 5],
                mode="lines",
                name="5 cm",
                showlegend=False,
                line={"color": TRUTH, "dash": "dot", "width": 1.5},
                hoverinfo="name",
            ),
            row=1,
            col=2,
        )
    ep = first["episode"]
    fig.update_yaxes(title_text="cm", range=[0, 60], row=1, col=2)
    fig.update_xaxes(title_text="step", row=1, col=2)
    fig.update_layout(
        title={
            "text": f"{title}<br><sup>{ep['cell']} #{ep['index']}, {ep['built']['instance']}, scale "
            f"{ep['built']['object_scale']}: {ep['lang']}</sup>",
            "x": 0.01,
        },
        scene={"aspectmode": "data", "xaxis_title": "x (m)", "yaxis_title": "y (m)", "zaxis_title": "z (m)"},
        legend={"orientation": "h", "y": -0.08, "font": {"size": 10}},
        margin={"l": 0, "r": 0, "t": 80, "b": 0},
        height=600,
    )
    return fig


def r2_summary_rows(bundle: Path) -> list[dict]:
    """The R2 summary rates per group and cell (from summary.json of the R2 media)."""
    s = json.loads((bundle.parent / "summary.json").read_text())["rates"]
    return [
        {"group": g, **{c: f"{v['wins']}/{v['n']}" if v["n"] else "—" for c, v in cells.items()}}
        for g, cells in s.items()
    ]
