"""Figure 3: one sample, both views, one column per layer; rows: the truth, then the dense, grid, regression heads."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from affordance_vla.affordance.schema import ViewMap
from affordance_vla.viz import draw
from affordance_vla.viz.bundle import Frame
from affordance_vla.viz.style import HEAD_COLOR, HEAD_LABEL, INK, LAYER_TITLE, LAYERS, MUTE, TRUTH, bare

ROWS = ("truth", "dense", "grid", "regression")
THR = 0.30  # cells below this score get no line / arrow / depth
TOPK = 14  # lines and arrows: the strongest cells only (a head's score is high in many places)


def row_maps(frame: Frame, row: str, seed: int) -> tuple[list[ViewMap], list[np.ndarray] | None]:
    """The ViewMaps of a row and, for the instruction column, the per-cell score maps (None: the row has none)."""
    if row == "truth":
        maps = frame.truth_maps("dense")
        return maps, [m for m in frame.labels("dense")["named"]]
    if row == "regression":
        return frame.regression_maps(seed), None
    _, _, maps = frame.decode(row, seed)
    sel = 1.0 / (1.0 + np.exp(-frame.pred(row, seed)["sel"]))
    return maps, list(sel)


def _panel(ax, frame: Frame, v: int, vm: ViewMap, sel, layer: str, color: str, row: str) -> None:
    # a label map has real directions only on the demonstrated target (the templates' are placeholders)
    only = frame.labels("dense")["field_ok"][v] if row == "truth" else None
    size = frame.rgb.shape[1]
    stride = 6 if vm.patch == 1 else 1
    dim = 0.35 if layer in ("closing", "approach") else 0.0
    draw.show_image(ax, frame.rgb[v], dim)
    if layer == "score":
        draw.heat(ax, vm.score, size, alpha=0.75, mask=vm.score > 0.04)
    elif layer == "closing":
        g = draw.cell_geometry(vm, THR, stride, only, TOPK)
        if len(g["rows"]):
            draw.draw_lines(ax, vm, g, color)
    elif layer == "approach":
        g = draw.cell_geometry(vm, THR, stride, only, TOPK)
        if len(g["rows"]):
            draw.draw_arrows(ax, vm, g, color)
    elif layer == "contact_depth":
        z = vm.cdepth if vm.cdepth is not None else vm.depth
        draw.heat(
            ax,
            np.where(vm.score >= THR, z, np.nan),
            size,
            cmap="plasma_r",
            vmin=0.4,
            vmax=1.6,
            alpha=0.85,
            mask=vm.score >= THR,
        )
    elif layer == "confidence":
        if row == "truth":
            ax.text(
                size / 2,
                size / 2,
                "no label:\nderived in training\n(contact within 3 cm)",
                ha="center",
                va="center",
                color="white",
                fontsize=7.5,
                bbox={"fc": INK, "ec": "none", "alpha": 0.7},
            )
        else:
            draw.heat(ax, vm.conf, size, cmap="magma", alpha=0.8, mask=np.ones(vm.conf.shape, bool))
    else:  # instruction
        if sel is None:
            ax.text(
                size / 2,
                size / 2,
                "not a map:\nthe instruction picks\nthe record directly",
                ha="center",
                va="center",
                color="white",
                fontsize=7.5,
                bbox={"fc": INK, "ec": "none", "alpha": 0.7},
            )
        else:
            draw.heat(ax, np.asarray(sel[v]), size, cmap="cividis", alpha=0.8, mask=np.asarray(sel[v]) > 0.02)


def layers_figure(frame: Frame, seed: int = 0, rows: tuple[str, ...] = ROWS):
    """(figure) 2 views x len(rows) rows x 6 layers."""
    data = {r: row_maps(frame, r, seed) for r in rows}
    n_r = len(rows) * 2
    fig, axes = plt.subplots(n_r, len(LAYERS), figsize=(len(LAYERS) * 1.75 + 1.1, n_r * 1.72 + 0.9), squeeze=False)
    fig.subplots_adjust(wspace=0.03, hspace=0.05, left=0.1, top=0.9, bottom=0.01, right=0.995)
    for k, row in enumerate(rows):
        maps, sel = data[row]
        color = TRUTH if row == "truth" else HEAD_COLOR[row]
        for v in range(2):
            for j, layer in enumerate(LAYERS):
                ax = axes[2 * k + v, j]
                _panel(ax, frame, v, maps[v], sel, layer, color, row)
                bare(ax)
                if k == 0 and v == 0:
                    ax.set_title(LAYER_TITLE[layer], fontsize=8, loc="left", color=INK, pad=4)
            axes[2 * k + v, 0].set_ylabel(
                f"view {'LR'[v]}", rotation=0, ha="right", va="center", color=MUTE, fontsize=7.5, labelpad=4
            )
        name = "Truth (label map)" if row == "truth" else HEAD_LABEL[row]
        y_mid = (axes[2 * k, 0].get_position().y1 + axes[2 * k + 1, 0].get_position().y0) / 2
        fig.text(0.005, y_mid, name, rotation=90, va="center", ha="left", color=color, fontsize=10, fontweight="bold")
    fig.suptitle(
        f'{frame.meta["sample"]}  ·  "{frame.lang}"  ·  {frame.role["kind"]}, seed {seed}',
        x=0.1,
        ha="left",
        y=0.965,
        fontsize=10.5,
        fontweight="bold",
        color=INK,
    )
    return fig
