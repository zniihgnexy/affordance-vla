"""Figure 5 of the affordance-map report: what the map gives a downstream learner. One demonstration, and the demonstrations the map
produced from it without a new human demonstration: another feasible grasp on the same handle, another mug of the category in the
same place, a drawer pulled with the grasp moved along its handle. Only counterfactuals that succeeded in the simulator are kept
(EXPERIMENTS.md section 26); the five shown here are kept and replay in a fresh process.

Gripper paths (the 18 steps before the grasp): `rel` of the label file is the gripper centre in the robot's frame; it is put on the label frame by aligning it with the
contact at the grasp step (a translation; the label frame differs from the robot frame by a vertical offset of 0.68 m).
"""

from __future__ import annotations

import amap_data as D
import amap_figs as F
import numpy as np
import plotly.graph_objects as go

PATH_FROM, PATH_TO = 18, 3  # steps drawn before / after the grasp step
PALETTE = ["#4575b4", "#8e44ad", "#00a6a6", "#c2185b", "#7a5c00"]
TILE_X = 0.17  # the four tiles sit in one row
# tile -> (title, surface key, [(variant key, label)])
TILES = [
    ("same mug,<br>another grasp", "shift +1.5 cm",
     [("source", "source demonstration"), ("shift +1.5 cm", "mug: grasp moved +1.5 cm along the handle"),
      ("shift -1.5 cm", "mug: grasp moved -1.5 cm"), ("shift -3 cm", "mug: grasp moved -3 cm"), ("turn +30 deg", "turned +30 deg around the ring")]),
    ("another mug,<br>same place", "other mug (as placed)", [("other mug (as placed)", "another mug, as placed")]),
    ("another mug,<br>handle aligned", "other mug (handle aligned)", [("other mug (handle aligned)", "another mug, handle aligned")]),
    ("drawer,<br>grasp moved", "drawer slid +3 cm",
     [("drawer", "source demonstration"), ("drawer slid +3 cm", "drawer: grasp moved +3 cm"), ("drawer slid -3 cm", "drawer: grasp moved -3 cm")]),
]  # fmt: skip


def gripper_path(d: dict) -> np.ndarray:
    """Gripper centre around the grasp step, in the label frame (aligned with the contact at the grasp step)."""
    rel, ev = np.asarray(d["rel"], float), int(d["event_step"])
    path = rel + (np.asarray(d["contact"], float) - rel[ev])
    return path[max(ev - PATH_FROM, 0) : ev + PATH_TO]


def fig_downstream() -> go.Figure:
    cf, rec = D.load_counterfactuals(), D.load_cf_records()
    fig = go.Figure()
    seen: set[str] = set()
    colors = iter(PALETTE * 3)
    for t, (title, surface_key, variants) in enumerate(TILES):
        s = cf[surface_key]["surface_base"].astype(float)
        score = np.asarray(cf[surface_key]["surface_score"], float)
        anchor = s.mean(0)
        offset = np.array([(t - 1.5) * TILE_X - anchor[0], -anchor[1], -s[:, 2].min()])
        move = lambda p: np.atleast_2d(p) + offset  # noqa: E731
        p = move(s)
        grey = F.points(p[score < 0.02], "surface, no demonstrated contact", F.GREY, 2.0)
        grey.marker.opacity, grey.showlegend = 0.35, "grey" not in seen
        seen.add("grey")
        fig.add_trace(grey)
        hot = np.flatnonzero(score >= 0.02)
        hot = hot[np.argsort(score[hot])]
        sc = F.score_cloud(p[hot], score[hot], "carried map score", 3.6)
        sc.marker.showscale, sc.showlegend = "score" not in seen and t == 0, "score" not in seen
        seen.add("score")
        fig.add_trace(sc)
        for key, label in variants:
            d = cf[key]
            color = "#6b7280" if key in ("source", "drawer") else next(colors)
            path, contact = move(gripper_path(d)), move(d["contact"])[0]
            ok = key in ("source", "drawer") or rec.get(key, {}).get("kept")
            name = f"{label}" + ("" if key in ("source", "drawer") else " (kept)" if ok else "")
            fig.add_trace(go.Scatter3d(x=path[:, 0], y=path[:, 1], z=path[:, 2], mode="lines", name=name, line={"color": color, "width": 10},
                                       legendgroup=f"{t}{key}", hoverinfo="name"))  # fmt: skip
            fig.add_trace(F.points(contact, name, color, 10, "diamond", {"color": "black", "width": 2}))
            fig.data[-1].showlegend, fig.data[-1].legendgroup = False, f"{t}{key}"
        label = F.points([[(t - 1.5) * TILE_X, -0.1, -0.015]], "", "rgba(0,0,0,0)", 1, text=[f"<b>{title}</b>"], mode="text")
        label.showlegend = False
        fig.add_trace(label)
    F.layout(fig, "Figure 5. What the map gives downstream training: new checked demonstrations",
             "grey = the demonstration; coloured = retargeted ones that succeeded in the simulator; paths = gripper centre, 18 steps up to the contact",
             "m", None, 560, axes=False)  # fmt: skip
    return F.zoom(fig, {"x": 0.0, "y": -0.9, "z": 0.55}, [-0.33, 0.33], [-0.1, 0.08], [-0.07, 0.13], 480)
