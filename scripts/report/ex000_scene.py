"""Figures 0.2 (the example scene) and 3 (what the 2D head reads on it) of the review of 7 - 13 Dec 2026."""

from __future__ import annotations

import ex000_data as X
import numpy as np
from ex000_style import CAND, INK, MODEL, MUTED, TRUTH, figure, save
from matplotlib.patches import Rectangle

CROP = 34  # half-width in pixels of the zoom around the mug


def _outline(ax, view: int, scale: float = 1.0, offset=(0, 0)) -> None:
    mask = X.frame()["target_mask"][view].astype(float)
    ax.contour(mask, levels=[0.5], colors=[TRUTH], linewidths=2.2)


def _crop_box(view: int) -> tuple[float, float, float, float]:
    u, v = X.project(view, X.mug_centre())[0]
    return u - CROP, u + CROP, v + CROP, v - CROP  # xmin, xmax, ymax, ymin (image y points down)


def _panel(ax, view: int, zoom: bool) -> None:
    ax.imshow(X.frame()["rgb"][view], interpolation="bicubic" if zoom else "nearest")
    _outline(ax, view)
    if zoom:
        x0, x1, y1, y0 = _crop_box(view)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def _star(ax, view: int) -> None:
    u, v = X.project(view, X.truth_point())[0]
    ax.scatter([u], [v], s=330, marker="*", c=TRUTH, edgecolors="white", linewidths=1.4, zorder=5)


def _inset(ax, view: int):
    """The whole camera view as a small inset in the corner of a zoom panel, the zoom window boxed."""
    ins = ax.inset_axes([0.62, 0.60, 0.37, 0.39])
    _panel(ins, view, zoom=False)
    _star(ins, view)
    x0, x1, y1, y0 = _crop_box(view)
    ins.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=INK, lw=1.4))
    for s in ins.spines.values():
        s.set_visible(True)
        s.set_edgecolor(INK)
    return ins


def scene_figure(out):
    """0.2: both cameras of the example frame (zoom on the mug, whole view inset), mug outlined, true contact starred."""
    fig = figure(6.9)
    gs = fig.add_gridspec(1, 2, wspace=0.03, left=0.01, right=0.99, top=0.80, bottom=0.01)
    for col in range(2):
        ax = fig.add_subplot(gs[0, col])
        _panel(ax, col, zoom=True)
        _star(ax, col)
        _inset(ax, col)
        ax.set_title(f"camera {col}: zoom on the mug (inset: whole 224 x 224 view)", loc="left", color=INK, fontsize=12)
    fig.suptitle(
        "Example used throughout: M_tall_thin #0 (CoffeeSetupMug, seed %d)" % X.SEED,
        x=0.015,
        ha="left",
        y=0.985,
        fontsize=14.5,
        color=INK,
        weight="bold",
    )
    fig.text(0.015, 0.915, f"Instruction: \u201c{X.INSTRUCTION}\u201d", fontsize=12.5, color=INK)
    fig.text(0.015, 0.86, "green outline = target mug (the training mug scaled 0.8 x 0.8 x 1.3)      green star = true contact point on the handle",
             color=TRUTH, fontsize=12)  # fmt: skip
    return save(fig, out)


def head2d_figure(out):
    """3: the S3-2 2D head's decoded candidates around the mug in both views, the chosen one and the truth."""
    pts, conf, chosen = X.s32_candidates()
    fig = figure(6.9)
    gs = fig.add_gridspec(1, 2, wspace=0.03, left=0.01, right=0.99, top=0.80, bottom=0.01)
    for col in range(2):
        ax = fig.add_subplot(gs[0, col])
        _panel(ax, col, zoom=True)
        uv = X.project(col, pts)
        x0, x1, y1, y0 = _crop_box(col)
        for k, (u, v) in enumerate(uv):
            if not (np.isfinite(u) and x0 <= u <= x1 and y0 <= v <= y1):
                continue
            hit = k == chosen
            if hit:
                ax.scatter([u], [v], s=330, marker="X", c=MODEL, edgecolors="white", linewidths=1.4, zorder=6)
            else:
                ax.scatter([u], [v], s=230, marker="o", facecolors="none", edgecolors=CAND, linewidths=3, zorder=4)
            ax.annotate(f"conf {conf[k]:.2f}", (u, v), xytext=(-16, 14) if hit else (14, -6), textcoords="offset points",
                        ha="right" if hit else "left", color=MODEL if hit else INK, fontsize=12.5, weight="bold",
                        bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.8})  # fmt: skip
        _star(ax, col)
        ax.set_title(f"camera {col}, zoom on the mug", loc="left", color=INK, fontsize=12)
    err = X.err_cm(X.pred_point("s32"))
    top = int(np.argmax(conf))
    fig.suptitle(
        f"S3-2 2D head on the example: the selected contact is {err:.1f} cm from the true one",
        x=0.015,
        ha="left",
        y=0.985,
        fontsize=14.5,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.015,
        0.91,
        "red X = selected candidate     grey circle = other decoded candidate     green star = true contact point",
        fontsize=12.5,
        color=INK,
    )
    fig.text(0.015, 0.86, f"{len(pts)} candidates in 3D; 2 are on the mug. The most confident one ({conf[top]:.2f}) is a cabinet handle {pts[top][2]:.2f} m up, outside this crop.",
             color=MUTED, fontsize=12)  # fmt: skip
    return save(fig, out)


if __name__ == "__main__":
    print(scene_figure(X.FIGS / "fig_0_2_scene.png"))
    print(head2d_figure(X.FIGS / "fig_3_head2d.png"))
