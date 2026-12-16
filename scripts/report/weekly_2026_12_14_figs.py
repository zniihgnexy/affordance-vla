"""Figures drawn for the review of 14 - 20 Dec 2026 (AFFO-86): 0.1 timeline, 2.1 pipeline map, 4.1 branch merge.

Same look as the review of 7 - 13 Dec (`ex000_style`: standard v1, 1800 px wide, text >= 14 px at notebook width). Nothing here is a
result: the timeline and the merge diagram are drawn from dates and counts quoted in the records named in the notebook.
"""

from __future__ import annotations

from datetime import datetime

import ex000_flow as FL
from ex000_style import FAIL, INK, MUTED, NOLINE, PASS, PLAN, figure, save, sub
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

UTC0 = datetime(2026, 12, 14)  # the week starts on Monday 14 Dec; every time is UTC
END_H = 60.0  # the figure ends 16 Dec 12:00 (the day of writing)


def _h(day: int, hh: int, mm: int = 0) -> float:
    return (day - 14) * 24 + hh + mm / 60


# (start hour, end hour or None, label); the server was unreachable in these periods (the first began on 11 Dec 22:30)
OUTAGES = [(0.0, _h(14, 12, 19)), (_h(14, 14, 50), _h(14, 15, 0)), (_h(14, 16, 31), _h(15, 10, 12)), (_h(15, 11, 17), END_H)]
# (hour, label, colour), in time order; each event has its own row so that no label overlaps another
EVENTS = [
    (_h(14, 10, 6), "AFFO-73 (S5-4, route B in the closed loop) delivered", NOLINE),
    (_h(14, 11, 14), "AFFO-73 accepted", PASS),
    (_h(14, 11, 29), "approval 6: claim narrowed; stage 1-5 synthesis posted", PLAN),
    (_h(14, 12, 23), "AFFO-79 affordance-map report accepted", PASS),
    (_h(14, 14, 43), "approval 8: stage 6 opens (S6-1, S6-2, S6-3)", PLAN),
    (_h(14, 16, 25), "S6-3 integration branch accepted", PASS),
    (_h(14, 17, 33), "AFFO-81 map report (round 3) accepted", PASS),
    (_h(15, 10, 35), "S6-1 truth repair accepted", PASS),
    (_h(15, 10, 59), "S6-2 D-wrong run last seen at 112 / 120 episodes", FAIL),
]
SPANS = [  # (start, end, label, colour): work in progress
    (_h(14, 14, 57), _h(14, 16, 25), "S6-3 integration", PASS),
    (_h(14, 15, 1), _h(15, 10, 35), "S6-1 truth repair (delivered 14 Dec 16:29)", PASS),
    (_h(14, 16, 17), END_H, "S6-2 direction ablation: trial 4 episodes, paused, resumed, blocked", NOLINE),
]
ROW = 0.62


def timeline_figure(out):
    fig = figure(8.4)
    ax = fig.add_axes([0.02, 0.1, 0.96, 0.7])
    n = len(EVENTS) + len(SPANS)
    top = n * ROW + 0.7
    ax.set_xlim(0, END_H)
    ax.set_ylim(-1.0, top)
    ax.axis("off")
    for k in range(3):  # day bands
        ax.axvspan(24 * k, 24 * (k + 1), ymin=0.0, color="white" if k % 2 == 0 else "#f1eee9", zorder=0)
        ax.text(24 * k + 0.4, top - 0.05, ("Mon 14 Dec", "Tue 15 Dec", "Wed 16 Dec (to 12:00)")[k], fontsize=13, weight="bold", color=INK, va="top")
    for i, (hour, label, colour) in enumerate(EVENTS):
        y = top - 0.9 - i * ROW
        ax.plot([hour], [y], "o", color=colour, ms=10, zorder=4)
        left = hour > 36
        ax.text(hour + (-0.5 if left else 0.5), y, label, fontsize=12, color=INK, va="center", ha="right" if left else "left")
    for j, (a, b, label, colour) in enumerate(SPANS):
        y = top - 0.9 - (len(EVENTS) + j) * ROW
        ax.add_patch(FancyBboxPatch((a, y - 0.2), b - a, 0.4, boxstyle="round,pad=0,rounding_size=0.15", fc=colour, ec="none", alpha=0.85, zorder=3))
        ax.text(a + 0.5 if (b - a) > 30 else b + 0.5, y, label, va="center", fontsize=12, color="white" if (b - a) > 30 else INK, weight="bold" if (b - a) > 30 else "normal", zorder=5)
    ax.add_patch(FancyBboxPatch((0, -0.75), END_H, 0.5, boxstyle="square,pad=0", fc="#fbe3df", ec="none"))
    for a, b in OUTAGES:
        ax.add_patch(FancyBboxPatch((a, -0.7), max(b - a, 0.3), 0.4, boxstyle="square,pad=0", fc=FAIL, ec="none", zorder=2))
    ax.text(0.4, -0.5, "server unreachable", color="white", fontsize=12, weight="bold", va="center", zorder=3)
    ax.text(_h(15, 11, 30), -0.5, "down since 15 Dec 11:17", color="white", fontsize=12, weight="bold", va="center", zorder=3)
    fig.suptitle("14 - 16 Dec: stage 1-5 closed, stage 6 opened, the server went away", x=0.01, ha="left", y=0.975, fontsize=15, weight="bold", color=INK)
    sub(fig, "hours are UTC. Green = accepted, grey = delivered or in progress, blue = decision, red = failed or unreachable. The server was also down from 11 Dec 22:30 to 14 Dec 12:19, "
        "14 Dec 14:50-15:00, and 14 Dec 16:31 to 15 Dec 10:12 (four outages in all, the red bar).", width=125)
    fig.text(0.01, 0.03, "Sources: issue timestamps of AFFO-68, 73, 79, 80, 81, 82, 83, 85; docs/HANDOVER.md versions 77-83; EXPERIMENTS.md sections 30-35.", fontsize=11, color=MUTED)
    return save(fig, out)


# S6 tags on the pipeline links they test: (label, issue, stage index, colour)
S6_TAGS = [
    ("S6-1 benchmark truth repaired: route B 52 / 6 / 2", "AFFO-82", 1, PASS),
    ("S6-2 does the policy use the plan's direction?", "AFFO-83", 3.9, NOLINE),
    ("S6-3 stage 2-5 code in one branch (not in main)", "AFFO-85", None, PLAN),
]


def pipeline_map_figure(out):
    """Figure 2.1: the pipeline of the last review, with the experiments of this week on the link they test."""
    fig = figure(6.4)
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.8])
    ax.set_xlim(-0.1, 7.1)
    ax.set_ylim(-4.3, 1.35)
    ax.axis("off")
    for i, (name, desc) in enumerate(FL.STAGES):
        ax.add_patch(FancyBboxPatch((i + 0.04, 0.2), 0.84, 0.95, boxstyle="round,pad=0.02,rounding_size=0.08", fc="white", ec=INK, lw=1.8))
        ax.text(i + 0.46, 0.93, name, ha="center", va="center", fontsize=13.5, weight="bold", color=INK)
        ax.text(i + 0.46, 0.5, desc, ha="center", va="center", fontsize=10.5, color=MUTED, linespacing=1.15)
        if i < len(FL.STAGES) - 1:
            ax.add_patch(FancyArrowPatch((i + 0.9, 0.67), (i + 1.02, 0.67), arrowstyle="-|>", mutation_scale=18, color=INK, lw=1.8))
    ys = {"S6-1": -1.05, "S6-2": -1.95, "S6-3": -2.85}
    for label, issue, stage, colour in S6_TAGS:
        y = ys[label[:4]]
        if stage is not None:
            x0 = stage + 0.46 if stage == int(stage) else stage
            ax.add_patch(FancyArrowPatch((x0, 0.18), (x0, y + 0.2), arrowstyle="-", color=colour, lw=2, linestyle=":", zorder=1))
        ax.add_patch(FancyBboxPatch((0.04, y - 0.22), 6.84, 0.44, boxstyle="round,pad=0.01,rounding_size=0.18", fc="white", ec=colour, lw=3, zorder=2))
        FL._dot(ax, 0.3, y, colour, 0.1)
        ax.text(0.5, y, f"{label}   {issue}", va="center", fontsize=11.5, color=INK, weight="bold", zorder=3)
    ax.text(0.1, -3.55, "S6-2 is pending: its evaluation was at 112 / 120 episodes when the server went away.   S6-3 is a code merge: it tests no link.", fontsize=11.5, color=INK)
    for colour, text, x in ((PASS, "accepted, line passed or fix confirmed", 0.0), (PLAN, "accepted, no line (integration)", 2.6), (NOLINE, "pending", 5.0)):
        FL._dot(ax, x + 0.07, -4.05, colour)
        ax.text(x + 0.2, -4.05, text, va="center", fontsize=10.8, color=INK)
    fig.suptitle("The pipeline and where the three stage 6 tasks sit", x=0.01, ha="left", y=0.975, fontsize=15, weight="bold", color=INK)
    sub(fig, "same seven stages as the review of 7 - 13 Dec; S6-1 and S6-2 hang on the link they test (dotted line)")
    return save(fig, out)


MERGE_TIPS = [  # (label, x, y)
    ("affo-73\n(contains 20, 55, 59,\n60, 63, 65, 66, 71)", 0.12, 0.72),
    ("affo-72\n(S5-3, route A)", 0.12, 0.28),
]


def merge_figure(out):
    """Figure 4.1: ten code branches reach the integration branch through two tips."""
    fig = figure(5.0)
    ax = fig.add_axes([0.01, 0.06, 0.98, 0.72])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box = dict(boxstyle="round,pad=0.5,rounding_size=0.4", lw=2.4)
    ax.text(0.03, 0.74, "affo-73  (tip of 9 branches)\ncontains affo-20, 55, 59, 60,\n63, 65, 66, 71", ha="left", va="center", fontsize=13, color=INK, linespacing=1.35, bbox=dict(fc="white", ec=PLAN, **box))
    ax.text(0.03, 0.26, "affo-72  (S5-3, route A)", ha="left", va="center", fontsize=13, color=INK, bbox=dict(fc="white", ec=PLAN, **box))
    ax.add_patch(FancyArrowPatch((0.33, 0.72), (0.58, 0.55), arrowstyle="-|>", mutation_scale=22, color=INK, lw=2.2))
    ax.add_patch(FancyArrowPatch((0.27, 0.26), (0.58, 0.45), arrowstyle="-|>", mutation_scale=22, color=INK, lw=2.2))
    ax.text(0.45, 0.9, "merged in this order,\nno code file edited by hand", ha="center", va="center", fontsize=12.5, color=MUTED, linespacing=1.3)
    ax.text(0.62, 0.5, "agent/vla-engineer/affo-85\nintegration branch\n+320 files, no code dropped", ha="left", va="center", fontsize=13.5, weight="bold", color=INK, linespacing=1.4, bbox=dict(fc="white", ec=PASS, **box))
    ax.text(0.99, 0.12, "NOT in main: waits for approval 9 (AFFO-84)", ha="right", va="center", fontsize=12.5, color=FAIL, weight="bold")
    ax.text(0.01, -0.06, "AFFO-45 (the AFFO-43 line) is not merged. S6-1 and S6-2 are added after their acceptance.", fontsize=11.5, color=MUTED)
    fig.suptitle("S6-3: ten code branches in one testable branch", x=0.01, ha="left", y=0.975, fontsize=15, weight="bold", color=INK)
    sub(fig, "tests: server 1066 passed / 3 skipped, Mac 1057 / 6; reproduction: S5 checks 18 / 18, route B predictions 120 / 120 byte-identical", y=0.9)
    return save(fig, out)
