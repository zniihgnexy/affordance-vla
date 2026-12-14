"""R0 review: one episode as one page (panels A-G of the review standard, AFFO-49 comment `01a25b9e`) and its thumbnail row.

Page: header (id, task, condition, layout/style, group, head checkpoint, result); A input and C decoding; B the map
(predicted over truth, both views); D the 3D scene; E the record and plan tables; F the actions; G the result with the
key frames. Every panel that cannot be drawn says why (`no_data`).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from affordance_vla.viz import r0_action as act
from affordance_vla.viz.r0_data import Episode
from affordance_vla.viz.r0_maps_fig import panel_decode, panel_input, panel_map
from affordance_vla.viz.r0_scene3d import panel_scene3d
from affordance_vla.viz.r0_style import INK, MUTE, setup
from affordance_vla.viz.r0_tables import panel_result_text, panel_tables

W_IN, H_IN = 16.0, 33.0


def header_text(ep: Episode, head: dict, commit: str) -> tuple[str, str]:
    r, p = ep.row, ep.pred
    result = "SUCCESS" if r["success_map_plan"] else "FAIL"
    line1 = f"{r['id']}   ·   {r['task']}   ·   condition A (kitchen seen by the policy)   ·   seed {r['seed']} (index {r['index']})   ·   group {r['group'] or '-'}   ·   {result}"
    line2 = f"layout {p['layout_id']} / style {p['style_id']}   ·   map head: {head['checkpoint']} (seed {head['seed']})   ·   policy: F 4k (s2_2_F_merged_4000)   ·   commit {commit}   ·   instance: not named in the data (layout/style identify the kitchen)"
    return line1, line2


def page(ep: Episode, head: dict, commit: str, media: Path | None = None):
    setup()
    fig = plt.figure(figsize=(W_IN, H_IN))
    g = fig.add_gridspec(
        7,
        1,
        height_ratios=[0.5, 3.0, 8.2, 3.6, 3.6, 4.2, 3.4],
        hspace=0.28,
        left=0.04,
        right=0.97,
        top=0.985,
        bottom=0.01,
    )
    colour = "#b3261e" if not ep.row["frame_match"] else INK
    hd = fig.add_subplot(g[0])
    hd.axis("off")
    l1, l2 = header_text(ep, head, commit)
    hd.text(0, 0.85, l1, fontsize=11.5, fontweight="bold", va="top", color=colour)
    hd.text(0, 0.35, l2, fontsize=7.2, va="top", color=MUTE)
    if not ep.row["frame_match"]:
        hd.text(0.99, 0.85, "FRAME MISMATCH", fontsize=11, color="#b3261e", ha="right", va="top", fontweight="bold")
    top = g[1].subgridspec(1, 4, wspace=0.12)
    panel_input([fig.add_subplot(top[0]), fig.add_subplot(top[1])], ep)
    panel_decode([fig.add_subplot(top[2]), fig.add_subplot(top[3])], ep)
    panel_map(fig, g[2].subgridspec(4, 5, hspace=0.12, wspace=0.28), ep)
    sc = g[3].subgridspec(1, 2, wspace=0.12)
    panel_scene3d([fig.add_subplot(sc[0]), fig.add_subplot(sc[1])], ep)
    tb = g[4].subgridspec(1, 2, width_ratios=[1, 1.05], wspace=0.04)
    panel_tables([fig.add_subplot(tb[0]), fig.add_subplot(tb[1])], ep)
    ac = g[5].subgridspec(2, 4, hspace=0.45, wspace=0.28)
    act.panel_path(fig.add_subplot(ac[0, 0]), ep)
    act.panel_chunks(fig.add_subplot(ac[0, 1]))
    act.panel_distance(fig.add_subplot(ac[0, 2:]), ep)
    act.panel_gripper(fig.add_subplot(ac[1, 0]), ep)
    panel_result_text(fig.add_subplot(ac[1, 1:]), ep)
    kf = g[6].subgridspec(1, 4, wspace=0.08)
    act.panel_keyframes([fig.add_subplot(kf[k]) for k in range(4)], ep, media)
    return fig
