"""The base summary page and the all-episode thumbnail pages of the S4-0 gallery (AFFO-62, review standard v1).

`summary_page`: success per cell with its 95 % interval, the paired drop against the seen cell with its bootstrap
interval, the 15-point gate line, and the failure attribution per cell (`s4_0_pages.attribute`).
`thumb_page`: one page per cell, one row per episode (all of them, drawn in full or not): the left camera at step 0, the
selected point of panel C (no data for the base policy), the four key frames, the result and the attribution.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from affordance_vla.analysis.s4_0_draw import Episode, what_of
from affordance_vla.analysis.s4_0_gallery import MOMENTS
from affordance_vla.analysis.s4_0_pages import BLUE, GREEN, ORANGE, attribute

CLASSES = ("success", "action did not follow", "error after contact")
COLOURS = {"success": GREEN, "action did not follow": ORANGE, "error after contact": BLUE}


def attributions(eval_dir: Path, rows: list[dict]) -> dict[str, dict[int, dict[str, Any]]]:
    """{cell: {index: attribution}} for every recorded episode."""
    out: dict[str, dict[int, dict[str, Any]]] = {}
    for row in rows:
        episode = Episode(Path(eval_dir) / row["gallery"])
        out.setdefault(row["condition"], {})[row["index"]] = attribute(episode, row)
    return out


def summary_page(summary: dict[str, Any], by_cell: dict[str, dict[int, dict[str, Any]]]):
    """Three panels: success with intervals, paired drop with intervals and the gate, failure attribution."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cells = [(label, entry) for p in summary["platforms"].values() for label, entry in p["cells"].items()]
    names = [label for label, _ in cells]
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    ax = axes[0]
    rate = np.array([e["rate"] for _, e in cells]) * 100
    low = np.array([e["wilson95"][0] for _, e in cells]) * 100
    high = np.array([e["wilson95"][1] for _, e in cells]) * 100
    ax.bar(names, rate, color=[GREEN if n.endswith("seen") else BLUE for n in names])
    ax.errorbar(names, rate, yerr=[rate - low, high - rate], fmt="none", ecolor="black", capsize=3)
    ax.set_ylabel("success (%), Wilson 95 % interval")
    ax.set_title("Success per cell (60 paired episodes per cell)", fontsize=9)
    ax = axes[1]
    drops = [(label, e["vs_seen"]) for label, e in cells if e.get("vs_seen") and e["vs_seen"].get("pairs")]
    for k, (label, paired) in enumerate(drops):
        d, (lo, hi) = paired["drop"] * 100, [x * 100 for x in paired["ci95"]]
        ax.barh(k, d, color=ORANGE if lo > 0 else "grey")
        ax.errorbar(d, k, xerr=[[d - lo], [hi - d]], fmt="none", ecolor="black", capsize=3)
    ax.set_yticks(range(len(drops)), [label for label, _ in drops])
    ax.axvline(15, color="red", ls="--", label="gate: 15 points")
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("drop vs seen (points), paired, bootstrap 95 % interval")
    ax.set_title("Paired drop vs seen (orange: interval excludes 0)", fontsize=9)
    ax.legend(fontsize=7)
    ax = axes[2]
    bottom = np.zeros(len(names))
    for cls in CLASSES:
        counts = np.array([Counter(a["class"] for a in by_cell.get(n, {}).values())[cls] for n in names], dtype=float)
        ax.bar(names, counts, bottom=bottom, color=COLOURS[cls], label=cls)
        bottom += counts
    ax.set_ylabel("episodes")
    ax.set_title("Attribution (record-wrong: n/a, no record; 'other': none)", fontsize=9)
    ax.set_ylim(0, 78)
    ax.legend(fontsize=7, ncol=3, loc="upper center")
    for a in axes:
        a.tick_params(axis="x", labelrotation=35, labelsize=7)
    fig.tight_layout()
    return fig


def thumb_page(cell: str, rows: list[dict], eval_dir: Path, chosen: dict[tuple[str, int], str]):
    """One row per episode of `cell`: step-0 frame, C (no data), four key frames, result and attribution."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mine = sorted((r for r in rows if r["condition"] == cell), key=lambda r: r["index"])
    columns = 2 + len(MOMENTS) + 1
    fig, axes = plt.subplots(len(mine), columns, figsize=(1.55 * columns, 1.6 * len(mine)), squeeze=False,
                             gridspec_kw={"wspace": 0.03, "hspace": 0.28})
    for ax in axes.ravel():
        ax.axis("off")
    for r, row in enumerate(mine):
        episode = Episode(Path(eval_dir) / row["gallery"])
        attr = attribute(episode, row)
        steps = [0, *[episode.moments()[m] for m in MOMENTS]]
        for c, step in enumerate(steps):
            over = episode.overlay("left", step)
            col = 0 if c == 0 else c + 1
            ax = axes[r, col]
            ax.axis("on")
            ax.imshow(over["image"], extent=(0, 256, 256, 0))
            ax.plot(*over["past"].T, color=ORANGE, lw=0.9)
            ax.plot(*over["part"], marker="*", color=GREEN, ms=6, mec="black", mew=0.4)
            ax.set_xlim(0, 256)
            ax.set_ylim(256, 0)
            ax.set_xticks([])
            ax.set_yticks([])
            colour = "limegreen" if row["success"] else "red"
            for spine in ax.spines.values():
                spine.set_edgecolor(colour)
                spine.set_linewidth(1.5)
            if r == 0:
                ax.set_title(["input (step 0)", *MOMENTS][c], fontsize=7)
        axes[r, 1].text(0.5, 0.5, "C: no data\n(no map)", ha="center", va="center", fontsize=6, color="#555555")
        end = axes[r, columns - 1]
        drawn = "full page" if (cell, row["index"]) in chosen else "thumbnail only"
        end.text(0.0, 0.95, f"#{row['index']:02d}  {'SUCCESS' if row['success'] else 'FAIL'}\n{what_of(episode)}\n"
                 f"{attr['class']}\nclosest {attr['closest_cm']} cm\n{drawn}", fontsize=6, va="top")
    fig.suptitle(f"{cell}: every recorded episode (green border = success, red = fail); star = part position; "
                 "orange = executed gripper path", fontsize=9, y=0.995)
    return fig
