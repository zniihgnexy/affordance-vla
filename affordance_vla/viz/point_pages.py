"""The S5-3 review pages: round pages (A-E), the thumbnail page of every frame of a cell, and the summary page.

Which frames get a round page is decided by `select_rounds` from the scored rows alone (rules in its docstring, written
before any picture was looked at).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

from affordance_vla.affordance.lift import project
from affordance_vla.viz import point_panels as pp
from affordance_vla.viz.draw import show_image
from affordance_vla.viz.style import INK, MUTE, TRUTH, save, setup

DPI = 100  # media budget of the review pack: 20 MB


def select_rounds(rows: dict[str, list[dict]], ref: dict[str, list[dict]] | None = None) -> list[dict]:
    """Per cell, from the scored rows of the main model (`rows[cell]`, frame order) and the S3-2 head (`ref`):
    the first 2 frames in index order; the first frame of each class that is not a hit (position off, wrong target);
    the first frame the main model gets wrong and the S3-2 head hits (and the reverse). At most 6 per cell; a frame
    keeps every role it qualifies for. A class with no frame is written down (`missing`)."""
    picks: list[dict] = []
    for cell, rs in rows.items():
        roles: dict[str, list[str]] = {}

        def add(name: str, role: str, roles=roles) -> None:
            roles.setdefault(name, []).append(role)

        for r in rs[:2]:
            add(r["name"], "first in index order")
        missing = []
        for cls in ("offset", "wrong"):
            hit = next((r for r in rs if r["cls"] == cls), None)
            if hit:
                add(hit["name"], f"first {cls}")
            else:
                missing.append(cls)
        if ref is not None:
            by = {r["name"]: r for r in ref[cell]}
            worse = next((r for r in rs if r["cls"] != "hit" and by[r["name"]]["cls"] == "hit"), None)
            better = next((r for r in rs if r["cls"] == "hit" and by[r["name"]]["cls"] != "hit"), None)
            for found, role in ((worse, "main misses, S3-2 hits"), (better, "main hits, S3-2 misses")):
                if found:
                    add(found["name"], role)
                else:
                    missing.append(role)
        for name, rl in list(roles.items())[:6]:
            row = next(r for r in rs if r["name"] == name)
            picks.append({"cell": cell, "name": name, "roles": rl, "cls": row["cls"], "missing_in_cell": missing})
    return picks


def _header(fig, d: pp.PageData, roles: list[str]) -> None:
    h = d.header
    e = d.errors()
    cls = d.result_class()
    line1 = (
        f"{d.name}   task {h.get('task', '?')}   condition {h.get('cell', '?')}   instance {h.get('instance', '?')}   "
        f"scale {h.get('scale', '?')}   seed {h.get('seed', '?')}"
    )
    line2 = (
        f"method {h.get('method', '?')}   checkpoint {h.get('checkpoint', '?')}   commit {h.get('commit', '?')}   "
        f"frame_sha {str(h.get('frame_sha', ''))[:8]}   frame_match: n/a offline (the scored frame is the input)"
    )
    res = f"{pp.CLASS_NOTE[cls]}: {e['contact_cm']:.1f} cm" if e else "no record: counted as wrong target"
    fig.text(0.015, 0.992, line1, fontsize=9.5, fontweight="bold", va="top", color=INK)
    fig.text(0.015, 0.980, line2, fontsize=7.5, va="top", color=MUTE)
    fig.text(
        0.015, 0.971, f"instruction: {d.frame['lang']}   |   picked as: {'; '.join(roles)}", fontsize=7.5, va="top"
    )
    fig.text(
        0.985, 0.992, f"result: {res}", fontsize=10, fontweight="bold", va="top", ha="right", color=pp.CLASS_COLOR[cls]
    )
    fig.text(
        0.985, 0.980, "3D: robot base frame, m; distance cm; angle deg", fontsize=7, va="top", ha="right", color=MUTE
    )


def round_page(d: pp.PageData, roles: list[str], path: Path | str) -> Path:
    setup()
    plt.rcParams["savefig.dpi"] = DPI
    fig = plt.figure(figsize=(13, 22))
    gs = GridSpec(
        5,
        1,
        figure=fig,
        height_ratios=[2.7, 7.8, 3.0, 3.4, 3.6],
        hspace=0.22,
        top=0.955,
        bottom=0.015,
        left=0.04,
        right=0.98,
    )
    sub = lambda r, n, **kw: GridSpecFromSubplotSpec(1, n, subplot_spec=gs[r], **kw)  # noqa: E731
    pp.panel_a([fig.add_subplot(g) for g in sub(0, 2)], d)
    gb = GridSpecFromSubplotSpec(4, 5, subplot_spec=gs[1], hspace=0.12, wspace=0.06)
    pp.panel_b([[fig.add_subplot(gb[r, c]) for c in range(5)] for r in range(4)], d)
    pp.panel_c([fig.add_subplot(g) for g in sub(2, 2)], d)
    pp.panel_d([fig.add_subplot(g) for g in sub(3, 2, wspace=0.25)], d)
    ge = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[4], height_ratios=[4, 0.8])
    pp.panel_e(fig.add_subplot(ge[0]), d)
    pp.nodata(fig.add_subplot(ge[1]), pp.NO_F_G)
    for tag, ax_i in (("A", 0), ("B", 1), ("C", 2), ("D", 3), ("E", 4)):
        pos = gs[ax_i].get_position(fig)
        fig.text(0.008, pos.y1 - 0.004, tag, fontsize=14, fontweight="bold", color=INK, va="top")
    _header(fig, d, roles)
    return save(fig, path)


def thumbs_page(items: list[dict], title: str, path: Path | str, cols: int = 10) -> Path:
    """Every frame of a cell: view 0 with the selected point (red *) and the truth (green *), border and label by the
    outcome class. `items`: dicts with frame (rgb, K, T, gt), name, cls, error_cm, point (3D or None)."""
    setup()
    plt.rcParams["savefig.dpi"] = DPI
    rows = int(np.ceil(len(items) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 1.7, rows * 1.95 + 0.9), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, it in zip(axs.ravel(), items):
        show_image(ax, it["rgb"])
        for pt, col in ((it["truth"], TRUTH), (it["point"], pp.PRED)):
            if pt is None:
                continue
            pix, z = project(it["cam"], pt)
            if z[0] > 0 and np.isfinite(pix).all():
                ax.plot(*pix[0], "*", ms=8, color=col, mec="white", mew=0.5)
        ax.axis("on")
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_edgecolor(pp.CLASS_COLOR[it["cls"]])
            s.set_linewidth(2.5)
        err = "no record" if it["error_cm"] is None else f"{it['error_cm']:.1f} cm"
        ax.set_title(f"{it['name'].rsplit('_', 1)[1]}  {err}", fontsize=7, color=pp.CLASS_COLOR[it["cls"]])
    fig.suptitle(title, fontsize=10, fontweight="bold", y=0.995)
    fig.text(
        0.5,
        0.003,
        "green * truth, red * selected; border: green hit <= 3 cm, amber 3-10 cm, dark red > 10 cm "
        "or no record. G (keyframes) does not exist offline.",
        ha="center",
        fontsize=7.5,
        color=MUTE,
    )
    fig.tight_layout(rect=(0, 0.015, 1, 0.97))
    return save(fig, path)


def summary_page(scores: dict, methods: dict[str, str], cells: list[str], path: Path | str, line: dict) -> Path:
    """Stacked bars (hit / position off / wrong target / no record) per cell and method, the paired differences to
    the reference and the registered pass line. `scores`: the output of `s5_bench_score.py`."""
    setup()
    plt.rcParams["savefig.dpi"] = DPI
    fig, axs = plt.subplots(1, len(cells), figsize=(5.4 * len(cells), 5.4), squeeze=False)
    for ax, cell in zip(axs[0], cells):
        summ = scores["cells"][cell]["summary"]
        names = [m for m in methods if m in summ]
        bottom = np.zeros(len(names))
        for cls, col in (
            ("hit", pp.CLASS_COLOR["hit"]),
            ("offset", pp.CLASS_COLOR["offset"]),
            ("wrong", pp.CLASS_COLOR["wrong"]),
        ):
            vals = np.array([summ[m]["counts"][cls] / summ[m]["n"] for m in names])
            ax.bar(range(len(names)), vals, bottom=bottom, color=col, label=pp.CLASS_NOTE[cls])
            for i, (v, b) in enumerate(zip(vals, bottom)):
                if v > 0.05:
                    ax.text(i, b + v / 2, f"{v:.0%}", ha="center", va="center", color="white", fontsize=8)
            bottom += vals
        if cell == line["cell"]:
            ax.axhline(line["hit3_min"], color=INK, ls="--", lw=1)
            ax.text(
                len(names) - 0.5,
                line["hit3_min"] + 0.01,
                f"pass line: hit >= {line['hit3_min']:.0%}",
                ha="right",
                fontsize=7.5,
            )
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([methods[m] for m in names], rotation=25, ha="right", fontsize=8)
        ax.set_ylim(0, 1)
        ax.set_title(f"{cell}  (n = {summ[names[0]]['n']})")
    axs[0][0].set_ylabel("share of frames")
    axs[0][-1].legend(fontsize=7.5, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.suptitle("S5-3 route A (point-cloud head) on the S5 offline benchmark", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return save(fig, path)
