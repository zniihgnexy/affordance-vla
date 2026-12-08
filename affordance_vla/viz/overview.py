"""Figure 1: what stage 2 trains. Input -> frozen Qwen3-VL-4B features -> three heads -> maps / a record -> the
deterministic decoder -> `interaction_record/v1`. Frozen, trained and fixed-code parts have their own colours; the
thumbnails are the real outputs of the dense head on one sample of the bundle."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from affordance_vla.affordance.lift import project
from affordance_vla.viz import draw
from affordance_vla.viz.bundle import Frame
from affordance_vla.viz.layers_fig import _panel, row_maps
from affordance_vla.viz.style import FROZEN, HEAD_COLOR, INK, LAYER_TITLE, LAYERS, MUTE, TRAINED, TRUTH

FIXED = "#cfe3c8"  # fixed code, no learning
FIG_W, FIG_H = 16.0, 8.6
TITLE_H = 0.035  # height of a small title above an image slot, in axes units
ZOOM = 45  # half-width in pixels of the zoomed record overlay
ASPECT = FIG_W / FIG_H  # an axes-fraction width w is ASPECT * w taller than wide in axes units


def _box(ax, x, y, w, h, color, ec=MUTE, lw=1.0):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.002,rounding_size=0.008", fc=color, ec=ec, lw=lw))


def _text(ax, x, y, s, size=8.2, color=INK, ha="left", va="center", bold=False, mono=False):
    ax.text(
        x,
        y,
        s,
        fontsize=size,
        color=color,
        ha=ha,
        va=va,
        fontweight="bold" if bold else None,
        family="monospace" if mono else None,
        linespacing=1.25,
    )


def _arrow(ax, p, q, color=MUTE, lw=1.5, rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            p,
            q,
            arrowstyle="-|>",
            mutation_scale=12,
            color=color,
            lw=lw,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=0,
            shrinkB=0,
        )
    )


def _inset(ax, x, y, w):
    """A square image slot of axes-width w with its lower-left corner at (x, y)."""
    return ax.inset_axes([x, y, w, w * ASPECT])


def _mini(ax, x, y, w, draw_fn, title: str):
    a = _inset(ax, x, y, w)
    draw_fn(a)
    a.set_xticks([])
    a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
    a.set_title(title, fontsize=7.2, loc="left", pad=2, color=INK)


def _decoded_top(frame: Frame, head: str, seed: int):
    cands, sel, _ = frame.decode(head, seed)
    if not cands:
        return None
    return cands[int(np.argmax(sel))]


def _record_text(c, role: str) -> str:
    f = lambda v: "[" + ", ".join(f"{x:+.3f}" for x in np.asarray(v, float)) + "]"  # noqa: E731
    return (
        "interaction_record/v1\n"
        f"  part.role     {role}\n"
        f"  grasps[0]\n"
        f"    point       {f(c.point)}\n"
        f"    approach    {f(c.approach)}\n"
        f"    closing     {f(c.closing)}\n"
        f"    confidence  {c.confidence:.2f}\n"
        "  width, hold_width, motion:\n"
        "    from the part template\n"
        "  frame         base"
    )


def overview_figure(frame: Frame, params: dict[str, int], seed: int = 0):
    """The training-content overview, with the real data of `frame` (view L thumbnails, dense head, `seed`)."""
    fig = plt.figure(figsize=(FIG_W, FIG_H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    _text(
        ax,
        0.01,
        0.965,
        "What stage 2 trains: three heads on frozen VLM features, one deterministic decoder to the record",
        size=12.5,
        bold=True,
    )
    _text(
        ax,
        0.01,
        0.93,
        f"Real data: {frame.meta['sample']} (unseen kitchen and instance), the dense head, seed {seed}.",
        size=8.6,
        color=MUTE,
    )
    # 1. inputs
    _text(ax, 0.01, 0.885, "Input (per sample)", size=9, bold=True)
    for v, y in enumerate((0.60, 0.34)):
        a = _inset(ax, 0.01, y, 0.11)
        draw.show_image(a, frame.rgb[v])
        a.set_title(f"camera {'LR'[v]}, 224 x 224", fontsize=7.2, loc="left", pad=2, color=MUTE)
    _box(ax, 0.01, 0.19, 0.11, 0.1, "#ffffff")
    _text(ax, 0.065, 0.24, f"instruction\n“{frame.lang}”", size=8.2, ha="center")
    # 2. frozen encoder
    _box(ax, 0.155, 0.12, 0.175, 0.76, FROZEN, ec="#5b86b3", lw=1.4)
    _text(ax, 0.165, 0.855, "Qwen3-VL-4B", size=10.5, bold=True)
    _text(ax, 0.165, 0.825, "FROZEN: no gradient, features cached", size=8, color="#26456b", bold=True)
    for v in range(2):
        a = _inset(ax, 0.165 + v * 0.078, 0.575, 0.068)
        a.imshow(frame.arrays["pca_dense"][v], interpolation="nearest")
        a.axis("off")
    _text(
        ax,
        0.165,
        0.535,
        "patch features 16 x 16 x 1024\n(before the 2x2 merge), 3 PCA\ncomponents drawn as RGB",
        size=7.4,
        color="#26456b",
    )
    _text(
        ax, 0.165, 0.44, "after the 2x2 merge: 8 x 8 x 2560\n(what the language model sees)", size=7.4, color="#26456b"
    )
    _box(ax, 0.165, 0.26, 0.155, 0.09, "#ffffff", ec="#5b86b3")
    _text(ax, 0.2425, 0.305, "instruction embedding\n2560-d, same frozen VLM", size=7.6, ha="center")
    _arrow(ax, (0.125, 0.69), (0.153, 0.69), lw=1.8)
    _arrow(ax, (0.125, 0.24), (0.153, 0.24), lw=1.8)
    # 3. heads
    _text(ax, 0.365, 0.885, "Three heads, trained separately", size=9, bold=True)
    specs = (
        ("dense", 0.56, 0.27, "Dense head\n16 x 16 cells, 1024-d in\nconv trunk + instruction query"),
        ("grid", 0.335, 0.17, "Grid head\n8 x 8 cells, 2560-d in\nsame trunk, coarser cells"),
        ("regression", 0.12, 0.17, "Regression head\ntransformer over all tokens\n+ instruction -> one record"),
    )
    for name, y, h, txt in specs:
        _box(ax, 0.365, y, 0.155, h, TRAINED, ec=HEAD_COLOR[name], lw=2.0)
        _text(ax, 0.3725, y + h - 0.03, txt.split("\n")[0], size=9.5, bold=True)
        _text(ax, 0.3725, y + h / 2 - 0.012, "\n".join(txt.split("\n")[1:]), size=7.6)
        _text(
            ax,
            0.3725,
            y + 0.022,
            f"TRAINED: {params[name] / 1e6:.2f} M parameters",
            size=7.8,
            bold=True,
            color="#7a3d0b",
        )
        _arrow(ax, (0.332, 0.5), (0.363, y + h / 2), color=MUTE, lw=1.3, rad=0.0)
    # 4. outputs
    _text(ax, 0.555, 0.885, "Output of the dense head (sample's view L)", size=9, bold=True)
    maps, sel = row_maps(frame, "dense", seed)
    for k, layer in enumerate(LAYERS):
        col, row = k % 3, k // 3
        x, y = 0.555 + col * 0.088, 0.70 - row * 0.168
        _mini(
            ax,
            x,
            y,
            0.077,
            lambda a, layer=layer: _panel(a, frame, 0, maps[0], sel, layer, HEAD_COLOR["dense"], "dense"),
            LAYER_TITLE[layer],
        )
    _text(
        ax,
        0.555,
        0.505,
        "five layers per cell + the instruction's score; same outputs on 8 x 8 for the grid head",
        size=7.4,
        color=MUTE,
    )
    _text(ax, 0.555, 0.43, "Grid head: the six outputs on 8 x 8 cells.", size=7.8)
    _text(
        ax,
        0.555,
        0.205,
        "Regression head: no map. It gives one record\n(point, closing line, approach, ‘named target in view’,\n"
        "confidence) for the named target.",
        size=7.8,
    )
    _arrow(ax, (0.522, 0.70), (0.552, 0.70), color=HEAD_COLOR["dense"], lw=1.8)
    _arrow(ax, (0.522, 0.42), (0.552, 0.42), color=HEAD_COLOR["grid"], lw=1.8)
    _arrow(ax, (0.522, 0.205), (0.552, 0.205), color=HEAD_COLOR["regression"], lw=1.8)
    # 5. decode and record
    _text(ax, 0.835, 0.885, "Deterministic decode", size=9, bold=True)
    _box(ax, 0.835, 0.66, 0.155, 0.19, FIXED, ec="#7da36f", lw=1.4)
    _text(ax, 0.8425, 0.80, "FIXED CODE, no learning", size=7.8, bold=True, color="#2e5a22")
    _text(
        ax,
        0.8425,
        0.735,
        "peaks of the score map → contact\npixel + depth → 3D point (base frame)\n"
        "→ pair the two views → candidates;\ntop one by the instruction's score",
        size=7.3,
    )
    _arrow(ax, (0.80, 0.77), (0.833, 0.77), color=MUTE, lw=1.8)
    cand = _decoded_top(frame, "dense", seed)
    a = _inset(ax, 0.835, 0.335, 0.115)
    draw.show_image(a, frame.rgb[0])
    draw.draw_truth(a, frame.cameras[0], frame)
    if cand is not None:
        draw.draw_candidate(a, frame.cameras[0], cand.point, cand.closing, cand.approach, HEAD_COLOR["dense"])
    uv, _ = project(frame.cameras[0], frame.demo_grasp.point)
    cx, cy = np.clip(uv[0], ZOOM, 224 - ZOOM)
    a.set_xlim(cx - ZOOM, cx + ZOOM)
    a.set_ylim(cy + ZOOM, cy - ZOOM)
    a.set_title("record, zoomed: truth (green), dense (red)", fontsize=6.8, loc="left", pad=2, color=INK)
    # the arrow stops above the title of the zoomed image, so it does not cross the text
    _arrow(ax, (0.9125, 0.66), (0.9125, 0.335 + 0.115 * ASPECT + TITLE_H), color=MUTE, lw=1.6)
    if cand is not None:
        _box(ax, 0.835, 0.06, 0.155, 0.2, "#ffffff", ec=MUTE)
        _text(ax, 0.84, 0.16, _record_text(cand, frame.role["kind"]), size=6.5, mono=True)
    _arrow(ax, (0.9125, 0.335), (0.9125, 0.283), color=MUTE, lw=1.6)
    # legend
    for k, (c, lab) in enumerate(((FROZEN, "frozen"), (TRAINED, "trained in stage 2"), (FIXED, "fixed code"))):
        _box(ax, 0.155 + k * 0.12, 0.045, 0.012, 0.02, c)
        _text(ax, 0.172 + k * 0.12, 0.055, lab, size=7.8, color=MUTE)
    _text(
        ax,
        0.155,
        0.015,
        "Training: AdamW, 60 epochs + 40 epochs of the instruction projection; loss on labelled cells only "
        "(see the supervision figure). Truth in green everywhere.",
        size=7.2,
        color=MUTE,
    )
    ax.add_patch(plt.Rectangle((0, 0), 0.001, 0.001, fc=TRUTH, ec="none"))
    return fig
