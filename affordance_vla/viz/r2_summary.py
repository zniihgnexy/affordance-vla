"""R2 review pack: the summary page and the full thumbnail pages (review standard v1, sections 3 and 4; AFFO-66).

Everything here reads `summary.json` (made by scripts/rc365/s5_1_report.py from the episode records) and the data bundle
(scripts/report/r2_make_bundle.py); nothing is recomputed from a model. The colours are the standard's: truth green, model red,
plan given blue, executed path orange, other grey.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from affordance_vla.viz.r0_style import INK, MUTE, PATH, PLAN, TRUTH, setup
from affordance_vla.viz.r2_data import GROUPS, Bundle

CELLS = ("M_seen", "M_tall_thin", "D_seen")
S4_0_BASE = {"M_seen": (34, 60), "M_tall_thin": (17, 60), "D_seen": (41, 60)}
CLASS_COLOURS = {
    "record_wrong": "#b3261e",
    "followed_failed": PATH,
    "not_followed": "#7a5cc7",
    "other": MUTE,
    "success": TRUTH,
}
ROWS_PER_THUMB_PAGE = 20


def wilson(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson interval of a rate; only to draw the bars (the pre-registered intervals are the paired bootstrap ones)."""
    if n == 0:
        return 0.0, 0.0
    p = wins / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:+.1f}"


def success_bars(ax, summary: dict) -> None:
    width, colours = 0.2, {"C0": MUTE, "I-GT": PLAN, "K-GT": TRUTH, "K-Pred": "#b3261e"}
    for k, g in enumerate(GROUPS):
        for c, cell in enumerate(CELLS):
            r = summary["rates"][g][cell]
            if not r["n"]:
                continue
            lo, hi = wilson(r["wins"], r["n"])
            x = c + (k - 1.5) * width
            ax.bar(x, 100 * r["wins"] / r["n"], width * 0.9, color=colours[g], label=g if c == 0 else None)
            ax.errorbar(
                x,
                100 * r["wins"] / r["n"],
                yerr=[[100 * r["wins"] / r["n"] - 100 * lo], [100 * hi - 100 * r["wins"] / r["n"]]],
                color=INK,
                lw=0.8,
                capsize=2,
            )
            ax.text(x, 100 * hi + 1, f"{r['wins']}/{r['n']}", ha="center", fontsize=6, color=INK)
    for c, cell in enumerate(CELLS):
        wins, n = S4_0_BASE[cell]
        ax.hlines(100 * wins / n, c - 0.45, c + 0.45, colors=INK, linestyles=":", lw=0.9)
        ax.text(c + 0.46, 100 * wins / n, "S4-0 base", fontsize=5.5, va="center", color=MUTE)
    ax.set_xticks(range(len(CELLS)), CELLS)
    ax.set_ylabel("success (%)")
    ax.set_ylim(0, 105)
    ax.set_title("success per cell and group (bars: Wilson 95 % interval, for drawing only)", fontsize=8, loc="left")
    ax.legend(fontsize=6, frameon=False, ncol=4, loc="upper right")


def attribution_bars(ax, summary: dict) -> None:
    labels = []
    order = ["success", "record_wrong", "not_followed", "followed_failed", "other"]
    names = {
        "success": "followed, succeeded",
        "record_wrong": "record wrong",
        "not_followed": "record right, not followed",
        "followed_failed": "followed, failed after contact",
        "other": "other",
    }
    entries = [(g, c) for c in CELLS for g in GROUPS if summary["attribution"][g][c]["n"]]
    for i, (g, c) in enumerate(entries):
        counts = summary["attribution"][g][c]["classes"]
        bottom = 0
        for k in order:
            v = counts.get(k, 0)
            if v:
                ax.barh(
                    i,
                    v,
                    left=bottom,
                    color=CLASS_COLOURS.get(k, MUTE),
                    label=names[k] if names[k] not in labels else None,
                )
                labels.append(names[k]) if names[k] not in labels else None
                bottom += v
    ax.set_yticks(range(len(entries)), [f"{c} · {g}" for g, c in entries], fontsize=6)
    ax.invert_yaxis()
    ax.set_title(
        "every episode in exactly one class (v1 section 2 G; green = followed and succeeded)", fontsize=8, loc="left"
    )
    ax.legend(fontsize=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2)


def error_table(ax, summary: dict) -> None:
    ax.axis("off")
    head = [
        "group · cell",
        "n",
        "record→true (cm, median)",
        "first event→true (cm, median)",
        "within 5 cm",
        "approach err (deg)",
        "closing err (deg)",
    ]
    rows = []
    for c in CELLS:
        for g in GROUPS:
            e = summary["errors"][g][c]
            if not summary["rates"][g][c]["n"]:
                continue
            m = lambda k: "—" if not e[k]["n"] else f"{e[k]['median']:.1f}"  # noqa: E731
            f5 = e["first_event_within_5cm"]
            rows.append(
                [
                    f"{g} · {c}",
                    str(summary["rates"][g][c]["n"]),
                    m("record_contact_cm"),
                    m("first_event_cm"),
                    f"{f5['count']}/{f5['of']}",
                    m("approach_deg"),
                    m("closing_deg"),
                ]
            )
    table = ax.table(
        cellText=rows,
        colLabels=head,
        loc="upper left",
        cellLoc="left",
        colWidths=[0.17, 0.05, 0.17, 0.19, 0.1, 0.14, 0.14],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(6)
    table.scale(1, 1.05)
    ax.set_title("contact and direction errors (cm / degrees)", fontsize=8, loc="left")


def verdict(d: dict, passes: bool) -> str:
    """The line's verdict, or that it could not be evaluated (a group of the comparison has no episodes yet)."""
    missing = d.get("difference") is None and d.get("retained") is None and not d.get("ci_share_of_resamples")
    return "not evaluated (a group is missing)" if missing else str(passes)


def pass_lines_text(summary: dict) -> str:
    p = summary["pass_lines"]
    l1, l2, l3 = p["line1_k_gt_minus_c0"], p["line2_k_gt_minus_i_gt"], p["line3_retained_main"]
    ci = lambda c: "n/a" if not c else f"[{pct(c[0])}, {pct(c[1])}]"  # noqa: E731
    gd = p["line1_gap_difference"]
    retained = (
        "undefined (K-GT - C0 <= 0)"
        if l3.get("retained") is None
        else f"{l3['retained']:.2f}, interval {l3.get('ci95')}"
    )
    return "\n".join(
        [
            "pass lines (pre-registered; no main conclusion drawn here)",
            f"1  M_tall_thin K-GT - C0 = {pct(l1.get('difference'))} points {ci(l1.get('ci95'))}   line: >= +10 and interval excludes 0  ->  {verdict(l1, l1['passes'])}",
            f"   gap(seen - tall_thin): K-GT {pct(p['line1_gap_k_gt'].get('gap'))}, C0 {pct(p['line1_gap_c0'].get('gap'))};"
            f" difference {pct(gd.get('gap_difference'))} {ci(gd.get('ci95'))}",
            f"2  M_tall_thin K-GT - I-GT = {pct(l2.get('difference'))} points {ci(l2.get('ci95'))}   line: interval excludes 0 above  ->  {verdict(l2, l2['passes'])}",
            f"3  retained gain (K-Pred - C0)/(K-GT - C0) on M_tall_thin = {retained}   line: >= 0.5  ->  {verdict(l3, l3['passes'])}",
        ]
    )


def summary_page(summary: dict, out: Path):
    setup()
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(
        3, 2, height_ratios=[1.0, 1.0, 0.45], hspace=0.35, wspace=0.18, left=0.085, right=0.98, top=0.96, bottom=0.03
    )
    success_bars(fig.add_subplot(gs[0, :]), summary)
    attribution_bars(fig.add_subplot(gs[1, 0]), summary)
    error_table(fig.add_subplot(gs[1, 1]), summary)
    text = fig.add_subplot(gs[2, :])
    text.axis("off")
    text.text(0, 1, pass_lines_text(summary), fontsize=8, va="top", family="monospace", color=INK)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def thumb_pages(bundle: Bundle, cell: str, out_dir: Path) -> list[Path]:
    """The full thumbnail pages of a cell: one row per episode, the groups side by side, five frames each (start, approach,
    contact, 1 s after, end), the result and the record error under each group. All episodes, not only the selected ones."""
    import cv2

    setup()
    indices = sorted({r["index"] for r in bundle.rows if r["cell"] == cell})
    groups = bundle.groups_of(cell)
    paths = []
    for page, start in enumerate(range(0, len(indices), ROWS_PER_THUMB_PAGE)):
        chunk = indices[start : start + ROWS_PER_THUMB_PAGE]
        fig, axes = plt.subplots(
            len(chunk), len(groups), figsize=(4.2 * len(groups), 0.78 * len(chunk) + 0.6), squeeze=False
        )
        for r, index in enumerate(chunk):
            for c, g in enumerate(groups):
                ax, row = axes[r][c], bundle.row(g, cell, index)
                ax.axis("off")
                path = bundle.thumb(g, cell, index)
                if row is None or not path.exists():
                    ax.text(0.5, 0.5, "no data: not run", ha="center", va="center", fontsize=6, color=MUTE)
                    continue
                ax.imshow(cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB))
                rec = row["record_cm"]
                note = (
                    f"{g} #{index} {'OK' if row['success'] else 'FAIL'}"
                    + ("" if rec is None else f" · record {rec:.1f} cm")
                    + ("" if row["frame_match"] is not False else " · FRAME MISMATCH")
                )
                ax.set_title(
                    note,
                    fontsize=5.5,
                    loc="left",
                    pad=1,
                    color="#b3261e" if row["frame_match"] is False else (TRUTH if row["success"] else INK),
                )
        fig.suptitle(
            f"{cell}: every episode, frames = start · approach · contact · 1 s after · end (left camera)",
            fontsize=8,
            x=0.01,
            ha="left",
        )
        fig.subplots_adjust(left=0.005, right=0.995, top=0.94, bottom=0.005, hspace=0.45, wspace=0.03)
        path = out_dir / f"thumbs_{cell}_{page}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=100, pil_kwargs={"quality": 80})
        plt.close(fig)
        paths.append(path)
    return paths
