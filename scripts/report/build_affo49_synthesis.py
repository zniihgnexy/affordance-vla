"""One-page evidence figure for the AFFO-49 stage 1-5 synthesis (VLA Lead, 2026-12-14).

Closed-loop numbers come from recompute73.json, a copy of the VLA Lead acceptance
recompute of AFFO-73 ($W/runs/rc365_category/affo73_accept/). The offline map counts
and the S3-1 edit numbers are typed in from EXPERIMENTS sections 28, 29 and 23b; since
2026-12-15 panel a is scored against the repaired benchmark truth v2 (section 32, S6-1).

Run on the Mac: python scripts/report/build_affo49_synthesis.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MEDIA = ROOT / "report" / "media" / "affo49_synthesis"
REC = json.loads((MEDIA / "recompute73.json").read_text())
OUT = MEDIA / "synthesis_stage1_5.png"

BG = "#f8f7f4"
INK = "#1f2933"
MUTED = "#6b7280"
C_HIT, C_OFF, C_WRONG = "#1f9d6b", "#d98a00", "#d64532"
GROUP_COLORS = {
    "C0": "#6b7280",
    "I-GT": "#2f5fdf",
    "K-GT": "#1f9d6b",
    "K-Pred": "#d64532",
    "K-Pred-Reg": "#7a1c14",
}
CELL = "M_tall_thin"
N = 60


def style(ax: plt.Axes, title: str) -> None:
    ax.set_facecolor(BG)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=INK, labelsize=11)
    ax.set_title(title, loc="left", fontsize=13.5, color=INK, fontweight="bold", pad=10)


def panel_map(ax: plt.Axes) -> None:
    rows = [  # hit <= 3 cm, 3-10 cm, > 10 cm or nothing decoded (60 tall-thin frames, v2 truth of S6-1)
        ("2D head (S5-1 K-Pred)", 4, 23, 33),
        ("route A: point-cloud head (S5-3)", 5, 7, 48),
        ("route B: 3D map registration (S5-2)", 52, 6, 2),  # old truth: 41 / 17 / 2
    ]
    for i, (name, hit, off, wrong) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.barh(y, hit, color=C_HIT, height=0.6)
        ax.barh(y, off, left=hit, color=C_OFF, height=0.6)
        ax.barh(y, wrong, left=hit + off, color=C_WRONG, height=0.6)
        for left, val in ((0, hit), (hit, off), (hit + off, wrong)):
            if val >= 3:
                ax.text(left + val / 2, y, str(val), ha="center", va="center", color="white", fontsize=12, fontweight="bold")
    ax.axvline(30, color=INK, ls="--", lw=1.2)
    ax.text(30.5, 2.42, "pass line: hit >= 30 / 60", fontsize=10.5, color=INK, va="bottom")
    ax.text(0.5, 2.42, "v2 truth (S6-1); old truth: B 41 / 17 / 2", fontsize=10.5, color=MUTED, va="bottom")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)], fontsize=11.5)
    ax.set_xlim(0, 60)
    ax.set_ylim(-0.5, 2.85)
    ax.set_xlabel("tall-thin mug frames (of 60): planned contact vs the true handle point", fontsize=11, color=INK)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (C_HIT, C_OFF, C_WRONG)]
    ax.legend(handles, ["<= 3 cm (hit)", "3-10 cm (off)", "> 10 cm or none (wrong)"], loc="lower right",
              fontsize=10, frameon=False, bbox_to_anchor=(1.0, -0.36), ncol=3)
    style(ax, "a  The map: only route B reads the handle (offline, no policy)")


def panel_reach(ax: plt.Axes) -> None:
    groups = list(GROUP_COLORS)
    x = range(len(groups))
    reach = [REC["errors"][f"{g}/{CELL}"]["fe_within_5cm"] for g in groups]
    succ = [REC["counts"][f"{g}/{CELL}"][0] for g in groups]
    close = [REC["errors"][f"{g}/{CELL}"]["closing_deg"]["median"] for g in groups]
    w = 0.38
    for i, g in enumerate(groups):
        ax.bar(i - w / 2, reach[i], w, color=GROUP_COLORS[g], alpha=0.35, edgecolor=GROUP_COLORS[g])
        ax.bar(i + w / 2, succ[i], w, color=GROUP_COLORS[g])
        ax.text(i - w / 2, reach[i] + 1, str(reach[i]), ha="center", fontsize=11.5, color=INK)
        ax.text(i + w / 2, succ[i] + 1, str(succ[i]), ha="center", fontsize=11.5, color=INK, fontweight="bold")
        ax.text(i, -9.5, f"closing {close[i]:.0f} deg", ha="center", fontsize=10, color=MUTED)
    ax.set_xticks(list(x))
    ax.set_xticklabels(groups, fontsize=11.5)
    ax.set_ylim(0, 66)
    ax.set_ylabel("episodes (of 60)", fontsize=11, color=INK)
    ax.text(0.01, 0.97, "light bar: first contact <= 5 cm from the handle point\ndark bar: success",
            transform=ax.transAxes, va="top", fontsize=10.5, color=INK)
    style(ax, "b  Closed loop, tall-thin: reaching rises, success stays flat")


def panel_forest(ax: plt.Axes) -> None:
    p = REC["paired"]
    rows = [
        ("K-GT - C0  (main line: needs >= +10)", p[f"{CELL}: K-GT - C0"]),
        ("K-GT - I-GT  (category line: needs > 0)", p[f"{CELL}: K-GT - I-GT"]),
        ("K-Pred-Reg - K-Pred  (route B vs 2D head)", p[f"{CELL}: K-Pred-Reg - K-Pred"]),
        ("K-Pred-Reg - K-GT", p[f"{CELL}: K-Pred-Reg - K-GT"]),
        ("K-Pred-Reg - C0", p[f"{CELL}: K-Pred-Reg - C0"]),
    ]
    for i, (name, r) in enumerate(rows):
        y = len(rows) - 1 - i
        lo, hi = r["ci_prereg"]
        d = r["diff_pts"]
        color = C_HIT if lo > 0 else INK
        ax.plot([lo, hi], [y, y], color=color, lw=2.5)
        ax.plot(d, y, "o", color=color, ms=9)
        ax.text(hi + 1.2, y, f"{d:+.1f}  [{lo:+.1f}, {hi:+.1f}]", va="center", fontsize=11, color=color)
    ax.axvline(0, color=MUTED, lw=1)
    ax.axvline(10, color=C_WRONG, lw=1.2, ls="--")
    ax.text(10.4, 4.45, "+10: pre-registered main line", fontsize=10, color=C_WRONG)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in reversed(rows)], fontsize=11)
    ax.set_xlim(-15, 40)
    ax.set_ylim(-0.6, 4.8)
    ax.set_xlabel("paired difference in success (points), 60 same-seed episodes, 95 % interval", fontsize=11, color=INK)
    style(ax, "c  Paired differences, tall-thin: only route B vs 2D head clears 0")


def panel_edits(ax: plt.Axes) -> None:
    rows = [  # S3-1, FiLM L3 4k, open loop: realised / expected action-chunk change
        ("contact position\n(gamma, n = 148)", 0.49, (0.43, 0.55)),
        ("approach\n(n = 397)", 0.09, None),
        ("closing line\n(n = 397)", 0.00, None),
        ("motion\n(n = 397)", 0.02, None),
    ]
    for i, (name, v, ci) in enumerate(rows):
        color = C_HIT if v >= 0.3 else C_WRONG
        ax.bar(i, v, 0.55, color=color)
        if ci:
            ax.plot([i, i], ci, color=INK, lw=1.5)
        ax.text(i, max(v, ci[1] if ci else v) + 0.02, f"{v:.2f}", ha="center", fontsize=12, color=INK, fontweight="bold")
    ax.axhline(0.3, color=INK, ls="--", lw=1)
    ax.text(3.45, 0.31, "'heard' >= 0.3", fontsize=10, color=INK, ha="right")
    ax.axhline(0.1, color=MUTED, ls=":", lw=1)
    ax.text(3.45, 0.11, "'not heard' < 0.1", fontsize=10, color=MUTED, ha="right")
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r[0] for r in rows], fontsize=10.5)
    ax.set_ylim(0, 0.65)
    ax.set_ylabel("realised / expected change of the action chunk", fontsize=11, color=INK)
    style(ax, "d  Why: the policy hears where, not which way (S3-1)")


def main() -> int:
    fig, axes = plt.subplots(2, 2, figsize=(17, 11.5), facecolor=BG)
    panel_map(axes[0, 0])
    panel_reach(axes[0, 1])
    panel_forest(axes[1, 0])
    panel_edits(axes[1, 1])
    fig.suptitle("AFFO-49, stages 1-5: a category 3D plan brings the hand to the handle, "
                 "but the policy does not use its direction, so success does not rise",
                 x=0.01, ha="left", fontsize=15.5, fontweight="bold", color=INK)
    fig.text(0.01, 0.004,
             "Sources: a = offline benchmark of S5-2/S5-3 (EXPERIMENTS 28-29), scored against the v2 truth of S6-1 (EXPERIMENTS 32); b, c = closed loop S5-1 + S5-4, "
             "VLA Lead recompute (affo73_accept/recompute73.json); d = S3-1 (EXPERIMENTS 23b),\n"
             "FiLM L3 4k, one plan field edited, open loop. In d the three direction fields use the post-hoc size ratio; their random-axis controls are 0.06 / 0.00 / 0.02.",
             fontsize=9.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.035, 1, 0.95), h_pad=4.5, w_pad=3)
    fig.savefig(OUT, dpi=110, facecolor=BG)
    print(OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
