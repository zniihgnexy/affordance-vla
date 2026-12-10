"""One look for all stage-2 figures: colours that mean the same thing everywhere, and small drawing helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

JPEG_QUALITY = 80  # pages saved as .jpg (S4-1 round 2: media size)
INK, MUTE, PAPER = "#1d2433", "#6b7385", "#faf8f4"
TRUTH, DEMO_TPL = "#1f9d6b", "#c9a227"  # demonstrated target / template targets
HEAD_COLOR = {"regression": "#5668a8", "grid": "#d9962b", "dense": "#d6432f"}
HEAD_LABEL = {"regression": "Regression", "grid": "Grid 8x8", "dense": "Dense 16x16"}
FROZEN, TRAINED = "#8fb3d9", "#f0a35e"  # frozen / trained blocks of the overview
SUPERVISION = {  # what a cell of the label map is for the loss (figure 2)
    "demo": ("#1f9d6b", "Demonstrated target: every field"),
    "template": ("#e0a82e", "Template instance: score + contact position only"),
    "left_out": ("#9c6bb5", "Left out: template faucet, or contact < 0.30 m from the camera"),
    "ignore": ("#8d8d8d", "IGNORE: object without a template (neither positive nor negative)"),
    "background": ("#dde3ec", "Background: labelled negative"),
}
LAYERS = ("score", "closing", "approach", "contact_depth", "confidence", "instruction")
LAYER_TITLE = {
    "score": "Score",
    "closing": "Closing line",
    "approach": "Approach",
    "contact_depth": "Contact depth",
    "confidence": "Confidence",
    "instruction": "Instruction",
}


def setup() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": PAPER,
            "axes.facecolor": PAPER,
            "savefig.facecolor": PAPER,
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.edgecolor": MUTE,
            "xtick.color": MUTE,
            "ytick.color": MUTE,
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 110,
            "savefig.dpi": 160,
        }
    )


def save(fig, path: Path | str, close: bool = True) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {"pil_kwargs": {"quality": JPEG_QUALITY}} if path.suffix.lower() in (".jpg", ".jpeg") else {}
    fig.savefig(path, bbox_inches="tight", pad_inches=0.15, **extra)
    if close:
        plt.close(fig)
    return path


def bare(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
