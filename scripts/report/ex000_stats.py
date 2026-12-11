"""Result figures of the review of 7 - 13 Dec 2026 that are drawn from recorded numbers (S1-2, S2-2, S3-1, S4-0, S5-2, S5-3).

The numbers are copied from the accepted records (docs/vla/2026-12-08 ... 2026-12-11, listed in `SOURCES`) and from the tracked
summary JSON next to the old figures; nothing is computed except Wilson intervals of a count. Each function draws one figure, 1800 px
wide, and returns its path.
"""

from __future__ import annotations

import ex000_data as X
import numpy as np
from ex000_style import CAND, FAIL, GRIPPER, INK, MODEL, MUTED, NOLINE, PASS, PLAN, TRUTH, figure, save, sub
from PIL import Image

HIT, OFFSET, WRONG = TRUTH, "#e6b422", MODEL
S4_0_SAMPLES = X.ROOT / "report/media/s4_0_gallery/condition_samples.jpg"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def _err(values: list[tuple[float, float, float]]) -> np.ndarray:
    """Asymmetric error bars (2, n) from (value, low, high)."""
    return np.array([[v - lo for v, lo, _ in values], [hi - v for v, _, hi in values]])


def s1_2_figure(out):
    """S1-2: how much of the plan's change the output realises, on the three existing interfaces (open loop, 12k steps)."""
    names = ["R1  plan embedding", "R2  embedding + moved plans", "R3  plan drawn on the image"]
    real = [(0.04, 0.03, 0.04), (0.56, 0.44, 0.67), (0.35, 0.27, 0.42)]
    rand, grey = [0.03, 0.51, 0.32], [0.06, 0.37, 0.12]
    fig = figure(6.2)
    ax = fig.add_axes([0.07, 0.15, 0.9, 0.68])
    x, w = np.arange(3), 0.26
    ax.axhspan(0.7, 1.0, color=PASS, alpha=0.08)
    ax.axhspan(0.0, 0.3, color=FAIL, alpha=0.07)
    ax.bar(
        x - w,
        [r[0] for r in real],
        w,
        yerr=_err(real),
        color=PLAN,
        capsize=5,
        label="plan moved to another real target",
    )
    ax.bar(x, rand, w, color=CAND, label="plan moved by a random shift of the same size")
    ax.bar(x + w, grey, w, color="#d9d9d9", label="grey images (plan only)")
    for i, r in enumerate(real):
        ax.text(i - w, r[2] + 0.02, f"{r[0]:.2f}", ha="center", fontsize=12, color=INK, weight="bold")
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1)
    ax.set_ylabel("gain γ: share of the label change\nthe output realises")
    ax.text(2.45, 0.85, "high ≥ 0.7", ha="right", color=PASS, fontsize=12)
    ax.text(2.45, 0.05, "low < 0.3", ha="right", color=FAIL, fontsize=12)
    ax.legend(loc="upper left", frameon=False, ncol=1)
    fig.suptitle(
        "S1-2: on the existing interfaces the plan moves the action only weakly",
        x=0.01,
        ha="left",
        y=0.975,
        fontsize=14.5,
        weight="bold",
        color=INK,
    )
    sub(
        fig,
        "open loop, 12k steps, 93 snapshots of 47 demonstration episodes; bars on the first column are 95 % intervals over episodes",
    )
    return save(fig, out)


def s2_2_figure(out):
    """S2-2: four ways of giving the plan (4k steps): open-loop gain and closed-loop success with the plan moved by 10 cm."""
    routes = ["R2 additive", "R3 drawn", "F  FiLM", "M  map token"]
    real = [(0.27, 0.23, 0.32), (0.12, 0.08, 0.16), (0.49, 0.43, 0.55), (0.04, 0.03, 0.05)]
    rand = [0.23, 0.14, 0.48, 0.03]
    true_k, moved_k = [31, 23, 40, 27], [24, 20, 9, 29]
    fig = figure(6.2)
    a1, a2 = fig.add_axes([0.07, 0.12, 0.4, 0.6]), fig.add_axes([0.57, 0.12, 0.41, 0.6])
    x, w = np.arange(4), 0.36
    a1.bar(x - w / 2, [r[0] for r in real], w, yerr=_err(real), color=PLAN, capsize=4, label="real other target")
    a1.bar(x + w / 2, rand, w, color=CAND, label="random shift")
    a1.set_xticks(x, routes, fontsize=10.5)
    a1.set_ylim(0, 0.8)
    a1.set_ylabel("open-loop gain γ")
    a1.set_title(
        "open loop: follows the plan's geometry,\nreal ≈ random shift for every route", loc="left", fontsize=12
    )
    a1.legend(frameon=False, loc="upper right")
    a2.bar(x - w / 2, [100 * k / 80 for k in true_k], w, color=PLAN, label="true plan")
    a2.bar(x + w / 2, [100 * k / 80 for k in moved_k], w, color=GRIPPER, label="plan moved 10 cm")
    for i in range(4):
        a2.text(i - w / 2, 100 * true_k[i] / 80 + 1.5, f"{true_k[i]}/80", ha="center", fontsize=10.5)
        a2.text(i + w / 2, 100 * moved_k[i] / 80 + 1.5, f"{moved_k[i]}/80", ha="center", fontsize=10.5)
    a2.set_xticks(x, routes, fontsize=10.5)
    a2.set_ylim(0, 70)
    a2.set_ylabel("closed-loop success (%)")
    a2.set_title("closed loop: only FiLM reacts (50 % → 11 %)", loc="left", fontsize=12)
    a2.legend(frameon=False, loc="upper right")
    fig.suptitle(
        "S2-2: FiLM is the way of injecting the plan that the policy follows most (chosen)",
        x=0.01,
        ha="left",
        y=0.975,
        fontsize=14.5,
        weight="bold",
        color=INK,
    )
    sub(fig, "ground-truth plans (ORACLE), one seed, 80 closed-loop episodes per bar")
    return save(fig, out)


def s3_1_figure(out):
    """S3-1: share of the expected change realised, per edited field of the plan (FiLM, L3 = full 21-number plan, 4k steps)."""
    fields = ["contact position\n(open loop, L3)", "approach\ndirection", "closing\nline", "motion\ndirection"]
    real = [(0.49, 0.43, 0.55), (-0.06, -0.07, -0.05), (0.00, -0.005, 0.005), (0.01, 0.00, 0.01)]
    ctrl = [0.48, -0.04, 0.00, 0.00]
    fig = figure(6.0)
    ax = fig.add_axes([0.08, 0.15, 0.9, 0.67])
    x, w = np.arange(4), 0.34
    ax.bar(
        x - w / 2,
        [r[0] for r in real],
        w,
        yerr=_err(real),
        color=[PASS, FAIL, FAIL, FAIL],
        capsize=5,
        label="edit of the field",
    )
    ax.bar(x + w / 2, ctrl, w, color=CAND, label="control: same edit about a random axis")
    for i, r in enumerate(real):
        ax.text(i - w / 2, max(r[2], 0) + 0.025, f"{r[0]:+.2f}", ha="center", fontsize=12, weight="bold")
    ax.axhline(0, color=INK, lw=1)
    ax.set_xticks(x, fields)
    ax.set_ylim(-0.12, 0.7)
    ax.set_ylabel("share of the expected change\nthe action realises (γ)")
    ax.legend(frameon=False, loc="upper right")
    fig.suptitle(
        "S3-1: the policy hears where the contact is, not which way to approach",
        x=0.01,
        ha="left",
        y=0.975,
        fontsize=14.5,
        weight="bold",
        color=INK,
    )
    sub(
        fig,
        "green: edit changes the action; red: field not heard (≈ 0). Position: 148 open-loop snapshots; fields: 397 snapshots; 95 % intervals over episodes",
    )
    return save(fig, out)


def _crop_sample(col: int) -> np.ndarray:
    """Close crop (second row) of the S4-0 sample sheet, same seed (episode 0): column 0 = M_seen, column 1 = M_tall_thin."""
    im = Image.open(S4_0_SAMPLES).convert("RGB")
    x0 = [20, 276][col]
    return np.asarray(im.crop((x0, 353, x0 + 232, 585)).resize((696, 696), Image.BICUBIC))


def s4_0_figure(out):
    """S4-0: the seen mug and the tall-thin mug (same seed) and the base policy's success on each."""
    fig = figure(5.6)
    for col, (title, c) in enumerate((("seen mug", PLAN), ("tall-thin mug (the example)", MODEL))):
        ax = fig.add_axes([0.01 + col * 0.25, 0.1, 0.24, 0.72])
        ax.imshow(_crop_sample(col))
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_edgecolor(c)
            s.set_linewidth(3)
        ax.set_title(title, color=c, fontsize=12.5, loc="left")
    ax = fig.add_axes([0.58, 0.17, 0.39, 0.62])
    ks = [(34, PLAN, "seen"), (17, MODEL, "tall-thin")]
    for i, (k, c, _) in enumerate(ks):
        lo, hi = wilson(k, 60)
        ax.bar(i, 100 * k / 60, 0.55, color=c, yerr=[[100 * (k / 60 - lo)], [100 * (hi - k / 60)]], capsize=6)
        ax.text(i, 100 * hi + 3, f"{k}/60", ha="center", fontsize=13, weight="bold")
    ax.set_xticks([0, 1], ["seen", "tall-thin"])
    ax.set_ylim(0, 90)
    ax.set_ylabel("base policy success (%)")
    ax.set_title("same seeds, 60 paired episodes", loc="left", fontsize=12)
    fig.suptitle(
        "S4-0: the base policy loses half of its success on the tall-thin mug",
        x=0.01,
        ha="left",
        y=0.975,
        fontsize=14.5,
        weight="bold",
        color=INK,
    )
    sub(
        fig,
        "paired drop +28.3 points [+15.0, +41.7] (bootstrap 95 %); bars: Wilson 95 % intervals (drawing only). Gate on the drawer platform D: not passed (+13.3 [−1.7, +28.3] < 15)",
    )
    return save(fig, out)


def _stacked(ax, rows: list[tuple[str, tuple[int, int, int], bool]], title: str) -> None:
    """Horizontal stacked bars of hit / offset / wrong counts out of 60; the bool marks the row to emphasise."""
    for i, (name, (h, o, w), strong) in enumerate(rows[::-1]):
        a = 1.0 if strong else 0.55
        ax.barh(i, h, color=HIT, alpha=a, height=0.62)
        ax.barh(i, o, left=h, color=OFFSET, alpha=a, height=0.62)
        ax.barh(i, w, left=h + o, color=WRONG, alpha=a, height=0.62)
        for val, left in ((h, 0), (o, h), (w, h + o)):
            if val >= 3:
                ax.text(
                    left + val / 2,
                    i,
                    str(val),
                    ha="center",
                    va="center",
                    color=INK if left == h else "white",
                    fontsize=12.5,
                    weight="bold",
                )
    ax.set_yticks(range(len(rows)), [r[0] for r in rows[::-1]])
    ax.set_xlim(0, 60)
    ax.set_xlabel("frames (of 60)")
    ax.set_title(title, loc="left", fontsize=12.5)


def _legend(fig, y):
    fig.text(0.07, y, "■ hit ≤ 3 cm", color=HIT, fontsize=12.5)
    fig.text(0.25, y, "■ offset 3 - 10 cm", color=OFFSET, fontsize=12.5)
    fig.text(0.46, y, "■ wrong target > 10 cm or no answer", color=WRONG, fontsize=12.5)


def s5_2_figure(out):
    """S5-2: route B against the S3-2 head on the 60 benchmark frames of each mug cell."""
    fig = figure(5.6)
    a1, a2 = fig.add_axes([0.24, 0.13, 0.72, 0.27]), fig.add_axes([0.24, 0.5, 0.72, 0.27])
    _stacked(
        a2,
        [("route B (B-geo)", (41, 17, 2), True), ("S3-2 2D head", (0, 25, 35), False)],
        "M_tall_thin (the example's cell)",
    )
    _stacked(a1, [("route B (B-geo)", (44, 15, 1), True), ("S3-2 2D head", (1, 28, 31), False)], "M_seen")
    _legend(fig, 0.855)
    fig.suptitle(
        "S5-2: reading the category map off the depth maps hits where the 2D head does not",
        x=0.01,
        ha="left",
        y=0.99,
        fontsize=14.5,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.07,
        0.02,
        "offline benchmark, 60 frames per cell; hit-rate difference on M_tall_thin +68.3 points [+56.7, +80.0]",
        color=MUTED,
        fontsize=11.5,
    )
    return save(fig, out)


def s5_3_figure(out):
    """S5-3: route A (point head) main model and two ablations on M_tall_thin, with route B and the 2D head for scale."""
    rows = [("route A, main", (5, 7, 48), True), ("route A, no VLM features", (9, 11, 40), True), ("route A, main frames only", (14, 21, 25), True),
            ("S3-2 2D head", (0, 25, 35), False), ("route B (B-geo)", (41, 17, 2), False)]  # fmt: skip
    fig = figure(5.6)
    ax = fig.add_axes([0.27, 0.13, 0.69, 0.66])
    _stacked(ax, rows, "")
    _legend(fig, 0.855)
    ax.axvline(30, color=NOLINE, ls=":", lw=1.5)
    ax.text(30.6, len(rows) - 0.45, "pass line: hit ≥ 50 % (30 frames) and wrong ≤ 10 %", fontsize=11.5, color=MUTED)
    fig.suptitle(
        "S5-3: the point-cloud head (route A) does not reach the line on M_tall_thin",
        x=0.01,
        ha="left",
        y=0.975,
        fontsize=14.5,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.01,
        0.015,
        "one training seed per variant; the last variant gives no answer on 21 frames; faded rows: other methods",
        color=MUTED,
        fontsize=11.5,
    )
    return save(fig, out)
