"""Figures of S7-2: one contact point taken from two directions, and the run's numbers (matplotlib; no simulator).

`example_plan_figure`: map -> record -> plan of two kept episodes of one scene (same contact point). The map is the
category map at that contact (it has no direction, so both rows show the same); the record and the plan carry each
episode's own direction (red) next to what the map says (grey).
`example_action_figure`: action -> outcome of the same two episodes: the hand before the grasp, at the closing command
(hand camera), carrying the mug, and the end state.
`numbers_figure`: per direction variant what happened to the attempts, how often two directions of a scene both worked,
and how far the executed closing line is from the planned one next to how far two directions of a scene are apart.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from affordance_vla.viz import draw
from affordance_vla.viz.category_pages import GREY, MODEL, arrows3d, header
from affordance_vla.viz.style import INK, save, setup

OK_COLOUR = "#2f9e5a"
REASON_COLOURS = {
    "ok": OK_COLOUR,
    "slipped": "#e8a33d",
    "task_not_done": "#d6c36a",
    "arrival": "#8c8c8c",
    "knocked": "#d6432f",
    "not_lifted": "#9a6fb0",
    "error": "#444444",
    "replay_failed": "#444444",
}
VIEW = (24, -70)  # elevation, azimuth of the 3D panels (robot base frame, x forward)
HALF_M = 0.07


def record_text(rec: dict, ev: dict, other: dict) -> str:
    """The episode's record in a few lines (base frame, cm and degrees)."""
    vec = lambda v: "(" + ", ".join(f"{x:+.2f}" for x in np.asarray(v, float)) + ")"  # noqa: E731
    contact = 100 * np.asarray(ev["contact"], float)
    mine, theirs = np.asarray(ev["closing"], float), np.asarray(other["closing"], float)
    diff = np.degrees(np.arccos(np.clip(abs(mine @ theirs), 0, 1)))
    return "\n".join(
        [
            f"direction variant   {rec['variant']}",
            f"contact (cm)        ({contact[0]:.1f}, {contact[1]:.1f}, {contact[2]:.1f})",
            f"plan closing line   {vec(ev['closing'])}",
            f"plan approach       {vec(ev['approach'])}",
            f"map closing line    {vec(ev['template_closing'])}",
            f"map approach        {vec(ev['template_approach'])}",
            f"to the other plan   {diff:.1f} deg (closing line)",
            f"executed vs plan    {rec['closing_err_deg']:.2f} deg (closing line)",
        ]
    )


def plan_panel(ax, ev: dict, title: str) -> None:
    """The mug near the contact (carried score, base frame) with the plan (red) and the map's own direction (grey)."""
    surface = np.asarray(ev["surface_base"], float)
    score = np.asarray(ev["surface_score"], float)
    centre = np.asarray(ev["contact"], float)
    near = np.linalg.norm(surface - centre, axis=1) < 1.4 * HALF_M
    ax.scatter(*surface[near].T, s=3.5, c=score[near], cmap="Reds", vmin=0, vmax=max(score.max(), 1e-6), linewidths=0)
    arrows3d(ax, centre, ev["template_closing"], ev["template_approach"], None, GREY, label="map direction")
    arrows3d(ax, centre, ev["closing"], ev["approach"], None, MODEL, label="plan direction")
    for axis, c in zip("xyz", centre):
        getattr(ax, f"set_{axis}lim")(c - HALF_M, c + HALF_M)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(*VIEW)
    ax.tick_params(labelsize=6)
    ax.set_title(title, fontsize=9, loc="left")


def example_plan_figure(out: Path, episodes: list[dict], head: list[str]) -> Path:
    """`episodes`: two dicts with `rec`, `ev` (label arrays), `map_rgb`, `map_view` (the left camera's ViewMap)."""
    setup()
    fig = plt.figure(figsize=(17, 9.2))
    gs = fig.add_gridspec(
        2, 3, top=0.86, bottom=0.03, left=0.02, right=0.985, hspace=0.22, wspace=0.08, width_ratios=[1, 1.15, 1.1]
    )
    for row, (e, other) in enumerate(zip(episodes, episodes[::-1])):
        ax = fig.add_subplot(gs[row, 0])
        draw.show_image(ax, e["map_rgb"], dim=0.25)
        draw.heat(ax, e["map_view"].score, e["map_rgb"].shape[0], cmap="magma", mask=e["map_view"].score > 0.02)
        ax.set_title(
            "map: where to grasp (same for both)" if row == 0 else "map (the same map)", fontsize=9, loc="left"
        )
        ax = fig.add_subplot(gs[row, 1])
        ax.axis("off")
        ax.text(
            0.0, 0.95, record_text(e["rec"], e["ev"], other["ev"]), va="top", fontsize=9, family="monospace", color=INK
        )
        ax.set_title(f"record and plan: {e['rec']['variant']}", fontsize=9, loc="left")
        ax = fig.add_subplot(gs[row, 2], projection="3d")
        plan_panel(ax, e["ev"], "plan on the mug (robot base frame)")
        if row == 0:
            ax.legend(fontsize=7, loc="upper left")
    header(fig, head)
    return save(fig, out)


def example_action_figure(out: Path, episodes: list[dict], head: list[str]) -> Path:
    """`episodes`: two dicts with `rec` and `frames` = [(title, rgb)] x 4 (approach, closing, carry, end)."""
    setup()
    fig, axes = plt.subplots(2, 4, figsize=(17, 9.0))
    fig.subplots_adjust(top=0.86, bottom=0.03, left=0.02, right=0.985, hspace=0.16, wspace=0.04)
    for row, e in enumerate(episodes):
        for col, (title, rgb) in enumerate(e["frames"]):
            draw.show_image(axes[row, col], rgb)
            axes[row, col].set_title(f"{e['rec']['variant']}: {title}", fontsize=9, loc="left")
        verdict = "success" if e["rec"]["success"] else f"fail: {e['rec']['reason']}"
        axes[row, 3].set_title(f"{e['rec']['variant']}: end, {verdict}", fontsize=9, loc="left", color=OK_COLOUR)
    header(fig, head)
    return save(fig, out)


def numbers_figure(out: Path, summary: dict, pair_deg: list[float], err_deg: list[float], head: list[str]) -> Path:
    """Left: attempts per variant by outcome. Middle: scenes in which both directions of a pair were kept. Right: the
    closing line's execution error against the difference between two directions of one scene."""
    setup()
    variants = sorted(summary["by_variant"])
    fig = plt.figure(figsize=(17, 6.4))
    gs = fig.add_gridspec(1, 3, top=0.80, bottom=0.2, left=0.05, right=0.985, wspace=0.28, width_ratios=[1.3, 1.1, 1])
    ax = fig.add_subplot(gs[0])
    bottom = np.zeros(len(variants))
    for reason, colour in REASON_COLOURS.items():
        n = np.array([summary["by_variant"][v]["reasons"].get(reason, 0) for v in variants], float)
        if n.any():
            ax.bar(variants, n, bottom=bottom, color=colour, label=reason)
            bottom += n
    ax.set_ylabel("attempts (one per scene)")
    ax.set_title("what happened, per direction variant", fontsize=9.5, loc="left")
    ax.legend(fontsize=7.5, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    ax.tick_params(axis="x", labelrotation=30, labelsize=8)
    ax = fig.add_subplot(gs[1])
    pairs = summary["variant_pairs_both_kept"]
    n = len(variants)
    grid = np.zeros((n, n))
    for key, count in pairs.items():
        a, b = key.split("|")
        grid[variants.index(a), variants.index(b)] = grid[variants.index(b), variants.index(a)] = count
    im = ax.imshow(np.ma.masked_where(np.eye(n, dtype=bool), grid), cmap="Greens")
    for i in range(n):
        for j in range(n):
            if i != j:
                dark = grid[i, j] > 0.6 * max(grid.max(), 1)
                ax.text(j, i, int(grid[i, j]), ha="center", va="center", fontsize=8, color="white" if dark else INK)
    ax.set_xticks(range(n), variants, rotation=40, fontsize=8)
    ax.set_yticks(range(n), variants, fontsize=8)
    ax.set_title("scenes where both variants succeeded", fontsize=9.5, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.046)
    ax = fig.add_subplot(gs[2])
    bins = np.arange(0, 95, 2.5)
    ax.hist(pair_deg, bins=bins, color=OK_COLOUR, alpha=0.8, label="between two directions of a scene")
    ax.hist(err_deg, bins=bins, color=MODEL, alpha=0.9, label="executed vs planned closing line")
    ax.set_xlabel("closing line angle (deg)")
    ax.set_ylabel("episodes / pairs")
    ax.legend(fontsize=8)
    ax.set_title("the plan is followed far more closely than directions differ", fontsize=9.5, loc="left")
    header(fig, head)
    return save(fig, out)
