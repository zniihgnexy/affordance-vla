"""One sample image per condition of the S4-0 test set (AFFO-62): the same seed in every cell of a platform.

From the recorded left camera at step 0: the whole frame with the part marked, and a close crop around the part
(the mug, or the drawer handle), so the instance, scale or handle model each cell puts in can be compared in the
same kitchen.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from affordance_vla.analysis.s4_0_draw import Episode, what_of

CROP = 40  # half-width, pixels of the 256 px frame


def condition_samples(eval_dir: Path, rows: list[dict], labels_by_platform: dict[str, list[str]], index: int = 0):
    """A figure, one row per platform: whole frame and part crop of episode `index` in every cell."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    by_key = {(r["condition"], r["index"]): r for r in rows}
    width = max(len(cells) for cells in labels_by_platform.values())
    fig, axes = plt.subplots(2 * len(labels_by_platform), width, figsize=(2.6 * width, 5.6 * len(labels_by_platform)),
                             squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for p, cells in enumerate(labels_by_platform.values()):
        for c, cell in enumerate(cells):
            row = by_key.get((cell, index))
            if row is None:
                axes[2 * p, c].text(0.5, 0.5, f"{cell}\nno episode {index}", ha="center", fontsize=7)
                continue
            episode = Episode(Path(eval_dir) / row["gallery"])
            over = episode.overlay("left", 0)
            image, (u, v) = over["image"], over["part"]
            axes[2 * p, c].imshow(image)
            axes[2 * p, c].plot(u, v, marker="+", color="#2ca02c", ms=14)
            axes[2 * p, c].set_title(f"{cell}\n{what_of(episode)}", fontsize=6.5)
            x0, y0 = int(np.clip(u - CROP, 0, 256 - 2 * CROP)), int(np.clip(v - CROP, 0, 256 - 2 * CROP))
            axes[2 * p + 1, c].imshow(image[y0: y0 + 2 * CROP, x0: x0 + 2 * CROP])
            for ax in axes[2 * p: 2 * p + 2, c]:
                ax.axis("off")
    fig.suptitle(f"Same seed (episode {index}), left camera, step 0: whole frame (green + = part) and close crop",
                 fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig
