"""Figure 6: loss of every layer of every head against epoch, three seeds (the logs of S2-1's training)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from affordance_vla.viz.bundle import HEADS, Bundle
from affordance_vla.viz.style import HEAD_COLOR, HEAD_LABEL, INK, MUTE

LAYERS = {
    "regression": ("point", "dir", "appr", "visible", "conf"),
    "grid": ("score", "dir", "appr", "cdepth", "offset", "conf"),
    "dense": ("score", "dir", "appr", "cdepth", "offset", "conf"),
}
NAME = {
    "point": "contact point",
    "dir": "closing line",
    "appr": "approach",
    "visible": "target in view",
    "conf": "confidence",
    "score": "score",
    "cdepth": "contact depth",
    "offset": "offset in cell",
}


def _series(history: list[dict], key: str) -> np.ndarray:
    return np.array([r[key] for r in history if key in r and "epoch" in r], float)


def curves_figure(b: Bundle):
    fig, axes = plt.subplots(len(HEADS), 6, figsize=(14, 7.4), squeeze=False)
    fig.subplots_adjust(hspace=0.5, wspace=0.34, left=0.075, right=0.995, top=0.9, bottom=0.07)
    best = {(r["head"], r["seed"]): r["best_epoch"] for r in b.train_record["runs"]}
    for i, head in enumerate(HEADS):
        for j in range(6):
            ax = axes[i, j]
            layers = LAYERS[head]
            if j >= len(layers):
                ax.axis("off")
                continue
            layer = layers[j]
            for seed in b.seeds:
                h = b.history(head, seed)
                for kind, ls in (("train", "--"), ("val", "-")):
                    y = _series(h, f"{kind}_{layer}")
                    ax.plot(
                        np.arange(len(y)), y, ls, color=HEAD_COLOR[head], lw=1.0, alpha=0.8 if kind == "val" else 0.5
                    )
                ax.axvline(best[(head, seed)], color=MUTE, lw=0.6, alpha=0.5)
            ax.set_title(NAME[layer], fontsize=9, loc="left")
            ax.tick_params(labelsize=7)
            ax.grid(alpha=0.2)
            if i == len(HEADS) - 1:
                ax.set_xlabel("epoch", fontsize=8)
        axes[i, 0].set_ylabel(HEAD_LABEL[head], color=HEAD_COLOR[head], fontweight="bold", fontsize=10)
    fig.text(
        0.075,
        0.97,
        "solid = validation loss (99 frames), dashed = training loss (654 frames, dropout on), one line per seed; "
        "grey verticals = the epoch kept for each seed",
        fontsize=8.5,
        color=INK,
        va="center",
    )
    return fig


def selection_curves_figure(b: Bundle):
    """The instruction projection's own training (stage 2 of the grid and dense heads): validation loss only."""
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.6))
    for ax, head in zip(axes, ("grid", "dense")):
        for seed in b.seeds:
            h = [r for r in b.history(head, seed) if "sel_epoch" in r]
            ax.plot([r["sel_epoch"] for r in h], [r["sel_val"] for r in h], color=HEAD_COLOR[head], lw=1.1, alpha=0.8)
        ax.set_title(f"{HEAD_LABEL[head]}: instruction projection, validation loss", fontsize=8.5, loc="left")
        ax.set_xlabel("epoch of stage 2", fontsize=8)
        ax.grid(alpha=0.2)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    return fig
