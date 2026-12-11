"""R2 review pack, S5-4 summary page (AFFO-73): success per group and cell, failure attribution, the start-of-episode pick, the retained gain of the
two heads with their intervals, and the error medians. Reads `summary.json` of `scripts/rc365/s5_4_report.py` only (no model, no NAS).

Colours: truth green, model red, plan given blue, executed path orange, other grey (review standard v1, section 1); K-Pred-Reg is drawn red
like K-Pred's map, with a darker tone, and K-Pred (the 2D head) red.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from affordance_vla.viz.r0_style import INK, MUTE, PLAN, TRUTH, setup
from affordance_vla.viz.r2_summary import CLASS_COLOURS, wilson

GROUPS = ("C0", "I-GT", "K-GT", "K-Pred", "K-Pred-Reg")
COLOURS = {"C0": MUTE, "I-GT": PLAN, "K-GT": TRUTH, "K-Pred": "#d6432f", "K-Pred-Reg": "#7a1d12"}
CELLS = ("M_seen", "M_tall_thin")
PICK_COLOURS = {"hit": "#1f9d6b", "position off": "#d98a00", "wrong target": "#d6432f", "nothing decoded": "#8d8d8d"}
ORDER = ("success", "record_wrong", "not_followed", "followed_failed", "other")
NAMES = {"success": "followed, succeeded", "record_wrong": "record wrong", "not_followed": "record right, not followed",
         "followed_failed": "followed, failed after contact", "other": "other"}


def success_bars(ax, s: dict) -> None:
    width = 0.15
    for k, g in enumerate(GROUPS):
        for c, cell in enumerate(CELLS):
            r = s["rates"][g][cell]
            if not r["n"]:
                continue
            x, p = c + (k - 2) * width, 100 * r["wins"] / r["n"]
            lo, hi = wilson(r["wins"], r["n"])
            ax.bar(x, p, width * 0.9, color=COLOURS[g], label=g if c == 0 else None)
            ax.errorbar(x, p, yerr=[[p - 100 * lo], [100 * hi - p]], color=INK, lw=0.8, capsize=2)
            ax.text(x, 100 * hi + 1.5, f"{r['wins']}/{r['n']}", ha="center", fontsize=6.5)
    ax.set_xticks(range(len(CELLS)), CELLS)
    ax.set_ylabel("success (%) of 60 paired episodes, Wilson 95 % bars", fontsize=7)
    ax.set_ylim(0, 60)
    ax.legend(fontsize=7, frameon=False, ncol=5, loc="upper right")
    ax.set_title("closed-loop success, same seeds in every group (K-Pred-Reg: this issue; the others are AFFO-66's, not rerun)", fontsize=8, loc="left")


def attribution_bars(ax, s: dict) -> None:
    entries = [(g, c) for c in CELLS for g in GROUPS if s["groups"][g][c]["attribution"]["n"]]
    seen = set()
    for i, (g, c) in enumerate(entries):
        counts, left = s["groups"][g][c]["attribution"]["classes"], 0
        for k in ORDER:
            if counts.get(k):
                ax.barh(i, counts[k], left=left, color=CLASS_COLOURS.get(k, MUTE), label=NAMES[k] if k not in seen else None)
                seen.add(k)
                left += counts[k]
    ax.set_yticks(range(len(entries)), [f"{c} · {g}" for g, c in entries], fontsize=6)
    ax.invert_yaxis()
    ax.set_title("every episode in exactly one class (v1 section 2 G)", fontsize=8, loc="left")
    ax.legend(fontsize=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2)


def pick_bars(ax, s: dict) -> None:
    entries = [(g, c) for c in CELLS for g in ("K-Pred", "K-Pred-Reg") if s["groups"][g][c]["pick"]["n"]]
    seen = set()
    for i, (g, c) in enumerate(entries):
        pick, left = s["groups"][g][c]["pick"], 0
        for k, colour in PICK_COLOURS.items():
            if pick[k]:
                ax.barh(i, pick[k], left=left, color=colour, label=k if k not in seen else None)
                ax.text(left + pick[k] / 2, i, str(pick[k]), ha="center", va="center", fontsize=6.5, color="white")
                seen.add(k)
                left += pick[k]
    ax.set_yticks(range(len(entries)), [f"{c} · {g}" for g, c in entries], fontsize=6)
    ax.invert_yaxis()
    ax.set_title("pick at the episode start: record contact to the true handle point (<= 3 cm / 3-10 / > 10)", fontsize=8, loc="left")
    ax.legend(fontsize=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=4)


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:+.1f}"


def text_block(s: dict) -> str:
    lines = ["retained gain (K-Pred-x - C0) / (K-GT - C0), bootstrap 95 % interval over the paired seeds (10000 draws, seed 20261210); AFFO-61's line: >= 0.5", ""]
    for cell in CELLS:
        for g in ("K-Pred", "K-Pred-Reg"):
            r = s["retained"][cell][g]
            if not r.get("pairs"):
                continue
            value = "undefined (K-GT - C0 <= 0)" if r["retained"] is None else f"{r['retained']:.2f}"
            interval = "-" if not r["ci95"] else f"[{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]"
            lines.append(f"  {cell:12s} {g:11s} (x - C0) {pct(r['pred_minus_ref']):>6s}  (K-GT - C0) {pct(r['gt_minus_ref']):>6s}  retained {value:>6s}  {interval}"
                         f"   [{r['ci_share_of_resamples']:.0%} of resamples with K-GT - C0 > 0]")
    lines += ["", "paired differences in points [95 % interval]:"]
    for cell in CELLS:
        for name in ("K-Pred-Reg-C0", "K-Pred-Reg-K-GT", "K-Pred-Reg-K-Pred"):
            d = s["paired"][cell][name]
            if d.get("pairs"):
                lines.append(f"  {cell:12s} {name:18s} {pct(d['difference']):>6s}  [{pct(d['ci95'][0])}, {pct(d['ci95'][1])}]")
    return "\n".join(lines)


def summary_page(summary: dict, out: Path) -> Path:
    setup()
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 0.55], hspace=0.38, wspace=0.18, left=0.085, right=0.98, top=0.96, bottom=0.03)
    success_bars(fig.add_subplot(gs[0, :]), summary)
    attribution_bars(fig.add_subplot(gs[1, 0]), summary)
    pick_bars(fig.add_subplot(gs[1, 1]), summary)
    text = fig.add_subplot(gs[2, :])
    text.axis("off")
    text.text(0, 1, text_block(summary), fontsize=8, va="top", family="monospace", color=INK)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out
