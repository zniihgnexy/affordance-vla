"""R0 review: write every picture of the review from the bundle (summary figures, thumbnail pages, the full pages of
the drawn episodes) under a media folder. Nothing here needs the NAS, the simulator or a GPU.

  media/summary/{flow,error,attribution,typical}.png   the figures that open the notebook
  media/thumbs/<task>.jpg                              all 80 episodes, one page per task
  media/pages/<id>.jpg                                 panels A-G of every drawn episode
  media/replay/<id>_{map,true}_key_<name>.jpg, <id>.mp4   made on the server by `scripts/rc365/r0_replay_states.py`
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from affordance_vla.viz.r0_data import Bundle
from affordance_vla.viz.r0_page import page
from affordance_vla.viz.r0_summary import fig_attribution, fig_error, fig_flow, fig_typical
from affordance_vla.viz.r0_thumbs import fig_task

PAGE_DPI, SUMMARY_DPI, THUMB_DPI = 62, 100, 66
JPEG_QUALITY = 70  # pages and thumbnails are JPEG (media budget of the review: 40 MB)


def _save(fig, path: Path, dpi: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        path,
        dpi=dpi,
        bbox_inches="tight",
        **({"pil_kwargs": {"quality": JPEG_QUALITY}} if path.suffix == ".jpg" else {}),
    )
    plt.close(fig)
    return path


def render_summary(b: Bundle, media: Path) -> dict[str, Path]:
    replay = media / "replay"
    figs = {
        "flow": fig_flow(b, replay),
        "error": fig_error(b),
        "attribution": fig_attribution(b),
        "typical": fig_typical(b),
    }
    return {k: _save(f, media / "summary" / f"{k}.png", SUMMARY_DPI) for k, f in figs.items()}


def render_thumbs(b: Bundle, media: Path) -> dict[str, Path]:
    tasks = sorted({r["task"] for r in b.table})
    return {t: _save(fig_task(b, t, media / "replay"), media / "thumbs" / f"{t}.jpg", THUMB_DPI) for t in tasks}


def render_pages(b: Bundle, media: Path) -> dict[str, Path]:
    out = {}
    for ep in b.episodes(drawn_only=True):
        out[ep.id] = _save(
            page(ep, b.index["head"], b.index["bundle_commit"], media / "replay"),
            media / "pages" / f"{ep.id}.jpg",
            PAGE_DPI,
        )
    return out
