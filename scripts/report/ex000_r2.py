"""Section S5-1 figures of the running example: the four R2 groups on `M_tall_thin` #0 (9a paths in 3D, 9b distance curves, 9c K-GT keyframes).

Reads the tracked R2 bundle (`report/media/2026-12-11_affordance_R2_review/bundle/episodes/M_tall_thin_000/<group>/`): per group the gripper
path `track.npz`, `plan_queries.json` (plan, first event, true contact in the world frame) and the recorded frames. No new numbers.
"""

from __future__ import annotations

import json
from functools import lru_cache

import cv2
import ex000_data as X
import numpy as np
import plotly.graph_objects as go
from ex000_style import GRIPPER, INK, MUTED, PLAN, TRUTH, figure, save

BUNDLE = X.ROOT / "report/media/2026-12-11_affordance_R2_review/bundle/episodes/M_tall_thin_000"
GROUPS = ("C0", "I-GT", "K-GT", "K-Pred")
COLOR = {"C0": "#7f7f7f", "I-GT": PLAN, "K-GT": GRIPPER, "K-Pred": "#d73027"}
SHOW_BEFORE, SHOW_AFTER = 70, 30  # steps of the 3D path drawn before and after the first close


@lru_cache(maxsize=1)
def runs() -> dict:
    out = {}
    for g in GROUPS:
        d = BUNDLE / g
        tr = np.load(d / "track.npz")
        q = json.loads((d / "plan_queries.json").read_text())
        out[g] = {"track": {k: tr[k] for k in tr.files}, "q": q, "ep": json.loads((d / "episode.json").read_text())}
    return out


def truth_world() -> np.ndarray:
    return np.asarray(runs()["C0"]["q"]["plan_queries"][0]["contact_world"], float)


def first_contact(group: str) -> dict:
    """Step, recorded distance (cm) to the true contact and the approach angle error at the first gripper close.

    `dist_cm` is the evaluation's own `first_event_distance` (5.2 / 3.6 / 3.6 / 4.8 cm in the R2 records); `track_cm` is the same
    instant read from the stored gripper-centre track, which is 0.5 - 0.6 cm smaller (a different reference point of the gripper)."""
    r = runs()[group]
    plan = r["q"]["plan"]
    step = plan["first_event_step"]
    track = 100 * float(np.linalg.norm(r["track"]["eef"][step] - truth_world()))
    return {
        "step": step,
        "dist_cm": 100 * plan["first_event_distance"],
        "track_cm": track,
        "approach_err_deg": plan["first_event_pose"]["approach_err_deg"],
        "success": r["ep"]["success"],
    }


def r2_paths_figure() -> go.Figure:
    """9a: the gripper paths of the four groups in the world frame, first contact marked, true contact and mug start."""
    fig = go.Figure()
    for g in GROUPS:
        fc = first_contact(g)
        eef = runs()[g]["track"]["eef"][max(0, fc["step"] - SHOW_BEFORE) : fc["step"] + SHOW_AFTER]
        fig.add_trace(go.Scatter3d(x=eef[:, 0], y=eef[:, 1], z=eef[:, 2], mode="lines", name=f"{g}: first contact {fc['dist_cm']:.1f} cm from truth, fails",
                                   line={"color": COLOR[g], "width": 7}, text=[f"{g} step {s}" for s in range(len(eef))], hoverinfo="text"))  # fmt: skip
        p = runs()[g]["track"]["eef"][fc["step"]]
        fig.add_trace(go.Scatter3d(x=[p[0]], y=[p[1]], z=[p[2]], mode="markers", showlegend=False, marker={"size": 9, "color": COLOR[g], "line": {"color": "black", "width": 3}},
                                   text=[f"{g}: first gripper close, step {fc['step']}"], hoverinfo="text"))  # fmt: skip
    t = truth_world()
    fig.add_trace(
        go.Scatter3d(
            x=[t[0]],
            y=[t[1]],
            z=[t[2]],
            mode="markers",
            name="true contact",
            marker={"size": 11, "color": TRUTH, "symbol": "diamond", "line": {"color": "black", "width": 2}},
        )
    )
    part = runs()["C0"]["track"]["part"][0, :3]
    fig.add_trace(
        go.Scatter3d(
            x=[part[0]],
            y=[part[1]],
            z=[part[2]],
            mode="markers",
            name="mug at the start",
            marker={"size": 8, "color": "#5b5b5b", "symbol": "square"},
        )
    )
    fig.update_layout(
        title={"text": "<b>S5-1: where the hand goes (M_tall_thin #0, same seed, four groups)</b><br><sup>the 70 steps before and the 30 steps after the first gripper close (big dot); all four groups fail on this episode</sup>", "x": 0.01},
        scene={"aspectmode": "cube", "camera": {"eye": {"x": -1.5, "y": -1.6, "z": 0.8}},
               **{f"{a}axis": {"title": {"text": f"{a} (m)", "font": {"size": 17}}, "tickfont": {"size": 14}, "nticks": 5} for a in "xyz"}},
        legend={"x": 0, "y": 0, "orientation": "h", "font": {"size": 16}, "bgcolor": "rgba(250,248,245,0.85)"},
        margin={"l": 0, "r": 0, "t": 90, "b": 0}, height=720, paper_bgcolor="#faf8f5",
    )  # fmt: skip
    return fig


def r2_distance_figure(out):
    """9b: distance from the gripper to the true contact against the step, the 5 cm line, first contacts and the time-out."""
    fig = figure(6.0)
    ax = fig.add_axes([0.07, 0.19, 0.9, 0.66])
    t = truth_world()
    for g in GROUPS:
        eef = runs()[g]["track"]["eef"]
        d = 100 * np.linalg.norm(eef - t, axis=1)
        fc = first_contact(g)
        ax.plot(d, color=COLOR[g], lw=2.6, label=f"{g}: first contact at step {fc['step']}, {fc['dist_cm']:.1f} cm")
        ax.scatter([fc["step"]], [fc["track_cm"]], s=130, color=COLOR[g], edgecolors="black", linewidths=2, zorder=5)
    ax.axhline(5, color=TRUTH, ls="--", lw=2)
    ax.text(598, 5.8, "5 cm", color=TRUTH, ha="right", fontsize=12.5)
    horizon = runs()["C0"]["ep"]["horizon"]
    ax.axvline(horizon, color=MUTED, ls=":", lw=2)
    ax.text(
        horizon - 8, 30, "time-out at step 600:\nall four groups fail", color=INK, ha="right", va="center", fontsize=12
    )
    ax.set_xlim(0, horizon + 6)
    ax.set_ylim(0, 56)
    ax.set_xlabel("environment step")
    ax.set_ylabel("distance to the true contact (cm)")
    ax.legend(loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.2))
    fig.text(
        0.07,
        0.01,
        "Curves: stored gripper-centre track. Legend: the records' first-contact distance (0.5 - 0.6 cm above the track at the same step).\nAfter the first close the hand moves on, so the later part of a curve is not about the contact.",
        color=MUTED,
        fontsize=11.5,
    )
    return save(fig, out)


def _frame(group: str, idx: int, side: str = "left") -> np.ndarray:
    z = np.load(BUNDLE / group / f"frames_{side}.npz")
    return cv2.cvtColor(cv2.imdecode(z[f"f{idx}"], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def _px(group: str, idx: int, p: np.ndarray, side: str = "left") -> np.ndarray:
    m = runs()[group]["track"][f"cam_{side}"][idx]
    h = m @ np.append(p, 1.0)
    return h[:2] / h[2]


def keyframes_figure(out, group: str = "K-GT"):
    """9c: the K-GT frame at the first close and 1 s later, planned approach direction (blue) and actual one (orange)."""
    r = runs()[group]
    plan, step = r["q"]["plan"], r["q"]["plan"]["first_event_step"]
    fs = r["track"]["frame_step"]
    idx = int(np.argmin(np.abs(fs - step)))
    later = min(idx + 10, len(fs) - 1)  # 10 frames at 10 fps = 1 s
    t = truth_world()
    planned = np.asarray(
        r["q"]["plan_queries"][0]["plan"][6:9], float
    )  # path_base: planned gripper travel before the contact
    actual = np.asarray(plan["first_event_pose"]["approach_motion"], float)
    fig = figure(6.7)
    for col, (i, label) in enumerate(((idx, "at the first gripper close"), (later, "1 s later"))):
        ax = fig.add_axes([0.01 + col * 0.5, 0.02, 0.48, 0.82])
        ax.imshow(_frame(group, i), interpolation="bicubic")
        c = _px(group, i, t)
        for vec, color, name in ((planned, PLAN, "planned approach"), (actual, GRIPPER, "actual approach")):
            tail = _px(group, i, t - 0.09 * vec)
            ax.annotate(
                "",
                xy=c,
                xytext=tail,
                arrowprops={"arrowstyle": "-|>", "color": color, "lw": 4, "mutation_scale": 26},
                zorder=4,
            )
            ax.plot([], [], color=color, lw=4, label=name)
        e = _px(group, i, r["track"]["eef"][fs[i]])
        ax.scatter(*e, s=140, c="none", edgecolors="white", linewidths=2.5, zorder=6)
        ax.scatter(*c, s=300, marker="*", c=TRUTH, edgecolors="white", linewidths=1.3, zorder=7)
        half = 62
        ax.set_xlim(c[0] - half, c[0] + half)
        ax.set_ylim(c[1] + half, c[1] - half)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{label} (step {fs[i]})", loc="left", color=INK)
        if col == 0:
            ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.85)
    fig.suptitle(
        f"S5-1 {group} on M_tall_thin #0: planned vs actual approach (angle between them {plan['first_event_pose']['approach_err_deg']:.0f} deg)",
        x=0.01,
        ha="left",
        y=0.985,
        fontsize=14,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.01,
        0.885,
        "green star = true contact     white ring = gripper centre     arrows end at the true contact",
        color=MUTED,
        fontsize=12,
    )
    return save(fig, out), idx, later


if __name__ == "__main__":
    for g in GROUPS:
        print(g, first_contact(g))
    print(r2_distance_figure(X.FIGS / "fig_9b_distance.png"))
    print(keyframes_figure(X.FIGS / "fig_9c_keyframes.png"))
