"""Plots of the interaction-descriptor checks (AFFO-32); matplotlib."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLOURS = {
    "mug_handle": "#d95f02",
    "mug_body": "#e6ab02",
    "other_object": "#a6761d",
    "drawer": "#1b9e77",
    "door": "#7570b3",
    "knob": "#e7298a",
    "faucet": "#1f78b4",
}


def pca_2d(x: np.ndarray, fit_on: np.ndarray) -> np.ndarray:
    """Project rows onto the two main axes of the rows `fit_on` (a boolean mask: pretrain only)."""
    mean = x[fit_on].mean(axis=0)
    _, _, vt = np.linalg.svd(x[fit_on] - mean, full_matrices=False)
    return (x - mean) @ vt[:2].T


def embedding_figure(path, xy: np.ndarray, action: np.ndarray, split: np.ndarray, title: str, seen: np.ndarray) -> None:
    """Scatter of 2D points coloured by action type; circles are pretrain (seen) events, triangles target events
    (unseen instances or kitchens), filled when the instance or kitchen was seen in pretrain, open otherwise."""
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    for name, colour in COLOURS.items():
        for marker, mask, fill in (
            ("o", (split == "pretrain") & (action == name), True),
            ("^", (split == "target") & (action == name) & seen, True),
            ("^", (split == "target") & (action == name) & ~seen, False),
        ):
            if mask.any():
                ax.scatter(
                    *xy[mask].T,
                    s=22,
                    marker=marker,
                    facecolors=colour if fill else "none",
                    edgecolors=colour,
                    linewidths=0.9,
                    alpha=0.85,
                )
    handles = [
        plt.Line2D([], [], marker="o", ls="", color=c, label=n) for n, c in COLOURS.items() if (action == n).any()
    ]
    handles += [
        plt.Line2D([], [], marker="o", ls="", color="k", label="pretrain event"),
        plt.Line2D([], [], marker="^", ls="", color="k", label="target event, unseen"),
    ]
    ax.legend(handles=handles, fontsize=7, loc="best")
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("PC 1 (axes fitted on pretrain events)", fontsize=8)
    ax.set_ylabel("PC 2", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
