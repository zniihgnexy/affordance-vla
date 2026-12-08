"""Figure 2: what the loss is told about every cell of one frame: demonstrated target, template instance, left out,
IGNORE, background; and which fields each kind of cell supervises (`affordance_vla/affordance/heads/targets.py`)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch

from affordance_vla.viz import draw
from affordance_vla.viz.bundle import Frame
from affordance_vla.viz.style import INK, MUTE, PAPER, SUPERVISION, bare

FIELDS = (
    "score",
    "contact position\n(offset, depth)",
    "closing line",
    "approach",
    "confidence",
    "instruction\nselection",
)
# per cell class: which fields it supervises (2 = positive label, 1 = trained as a negative, 0 = not supervised)
MATRIX = {
    "demo": (2, 2, 2, 2, 2, 2),
    "template": (2, 2, 0, 0, 2, 1),
    "background": (1, 0, 0, 0, 0, 1),
    "left_out": (0, 0, 0, 0, 0, 0),
    "ignore": (0, 0, 0, 0, 0, 0),
}
CLASSES = tuple(SUPERVISION)
SHORT = {
    "demo": "demo target",
    "template": "template",
    "background": "background",
    "left_out": "left out",
    "ignore": "IGNORE",
}


def cell_classes(frame: Frame) -> np.ndarray:
    """(2, g, g) array of class indices into CLASSES for the dense grid's cells."""
    lab, demo_inst = frame.labels("dense"), frame.demo["inst"]
    valid, ok, inst = lab["valid"], lab["field_ok"], lab["inst"]
    out = np.full(valid.shape, CLASSES.index("background"), int)
    out[valid & (inst >= 1) & (inst != demo_inst)] = CLASSES.index("template")
    out[valid & (inst == demo_inst) & (inst >= 1)] = CLASSES.index("demo")
    out[valid & ok] = CLASSES.index("demo")
    out[~valid & (inst != -1)] = CLASSES.index("left_out")
    out[inst == -1] = CLASSES.index("ignore")
    return out


def _tint(cls: np.ndarray) -> np.ndarray:
    img = np.zeros(cls.shape + (4,))
    for i, name in enumerate(CLASSES):
        img[cls == i, :3] = to_rgb(SUPERVISION[name][0])
    img[..., 3] = np.where(cls == CLASSES.index("background"), 0.0, 0.62)
    return img


def supervision_figure(frame: Frame):
    cls = cell_classes(frame)
    fig = plt.figure(figsize=(12.2, 4.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.55], wspace=0.06, left=0.01, right=0.995, top=0.88, bottom=0.24)
    for v in range(2):
        ax = fig.add_subplot(gs[0, v])
        draw.show_image(ax, frame.rgb[v], dim=0.15)
        ax.imshow(_tint(cls[v]), extent=(0, 224, 224, 0), interpolation="nearest")
        draw.draw_truth(ax, frame.cameras[v], frame, with_templates=True)
        n = cls.shape[-1]
        for k in range(1, n):
            ax.axhline(k * 224 / n, color="white", lw=0.25, alpha=0.5)
            ax.axvline(k * 224 / n, color="white", lw=0.25, alpha=0.5)
        ax.set_title(f"view {'LR'[v]}", loc="left", fontsize=9)
    axm = fig.add_subplot(gs[0, 2])
    rows = list(MATRIX)
    colour = {2: "#1f9d6b", 1: "#9db8cf", 0: "#ece8e0"}
    for i, name in enumerate(rows):
        axm.barh(i, 1.05, left=-1.15, height=0.8, color=SUPERVISION[name][0], alpha=0.85)
        axm.text(
            -0.62,
            i,
            SHORT[name],
            ha="center",
            va="center",
            fontsize=7.2,
            fontweight="bold",
            color="white" if name != "background" else INK,
        )
        for j, state in enumerate(MATRIX[name]):
            axm.add_patch(plt.Rectangle((j, i - 0.4), 0.92, 0.8, color=colour[state]))
            axm.text(
                j + 0.46,
                i,
                {2: "label", 1: "negative", 0: "-"}[state],
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if state == 2 else INK,
            )
    axm.set_xlim(-1.2, len(FIELDS))
    axm.set_ylim(len(rows) - 0.4, -0.9)
    axm.set_xticks([])
    axm.set_yticks([])
    for j, f in enumerate(FIELDS):
        axm.text(j + 0.46, -0.62, f, ha="center", va="bottom", fontsize=7.4, color=INK, linespacing=1.05)
    bare(axm)
    axm.set_title("What each kind of cell supervises", loc="left", fontsize=9)
    handles = [Patch(color=SUPERVISION[n][0], label=SUPERVISION[n][1]) for n in CLASSES]
    fig.legend(handles=handles, loc="lower left", ncol=2, frameon=False, fontsize=8, bbox_to_anchor=(0.01, 0.0))
    fig.text(
        0.62,
        0.02,
        "green marker = demonstrated record, yellow = template records, drawn by the module's overlay code",
        fontsize=7.5,
        color=MUTE,
    )
    n = {name: int((cls == i).sum()) for i, name in enumerate(CLASSES)}
    fig.suptitle(
        f'{frame.meta["sample"]}  ·  "{frame.lang}"  ·  cells of the 16x16 grid, both views: '
        + ", ".join(f"{k} {v}" for k, v in n.items()),
        x=0.01,
        ha="left",
        y=0.99,
        fontsize=9.5,
        fontweight="bold",
        color=INK,
    )
    fig.patch.set_facecolor(PAPER)
    return fig
