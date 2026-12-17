"""R0 review: what the drawn dense maps (panel B) say about where the high scores are, as numbers for the checklist item
"does the high-score area fall on the part it should" (review standard v1, section 6). Per episode and view the cells with
a score of at least `HIGH` are taken as the high-score area, each cell as the 3D contact point it predicts (the module's
`cell_geometry`, base frame), and compared with the oracle's true contact. Episodes whose map is not drawn are not counted.
"""

from __future__ import annotations

import numpy as np

from affordance_vla.viz.draw import cell_geometry
from affordance_vla.viz.r0_data import CONTACT_FAR_CM, CONTACT_OK_CM, Bundle

HIGH = 0.5  # a cell scoring at least this is in the high-score area


def view_stats(score: np.ndarray, points: np.ndarray, truth: np.ndarray, high: float = HIGH) -> dict:
    """One view: distance (cm) of the best-scoring cell's contact point to the true contact, the number of high cells and
    how many of them are within `CONTACT_FAR_CM` of it."""
    d = 100 * np.linalg.norm(np.asarray(points, float) - np.asarray(truth, float), axis=1)
    hi = np.asarray(score) >= high
    return {
        "peak_cm": float(d[int(np.argmax(score))]),
        "n_high": int(hi.sum()),
        "n_near": int((hi & (d <= CONTACT_FAR_CM)).sum()),
    }


def map_numbers(b: Bundle) -> dict | None:
    """Counts over the drawn episodes whose map is in the bundle; None if there is none."""
    eps = [e for e in b.episodes(drawn_only=True) if e.view_maps is not None]
    if not eps:
        return None
    per = []
    for e in eps:
        views = []
        for vm in e.view_maps:
            g = cell_geometry(vm, 0.0)
            views.append(view_stats(g["score"], g["p"], e.truth["point"]))
        per.append(
            {
                "peak_cm": min(v["peak_cm"] for v in views),
                "n_high": sum(v["n_high"] for v in views),
                "n_near": sum(v["n_near"] for v in views),
            }
        )
    peak = np.array([p["peak_cm"] for p in per])
    share = np.array([p["n_near"] / max(p["n_high"], 1) for p in per])
    return {
        "n": len(per),
        "high": HIGH,
        "cells_total": int(sum(vm.score.size for vm in eps[0].view_maps)),
        "n_high_median": float(np.median([p["n_high"] for p in per])),
        "some_high_within_10": int(sum(p["n_near"] > 0 for p in per)),
        "share_within_10_median": float(np.median(share)),
        "peak_within_3": int((peak <= CONTACT_OK_CM).sum()),
        "peak_3_10": int(((peak > CONTACT_OK_CM) & (peak <= CONTACT_FAR_CM)).sum()),
        "peak_over_10": int((peak > CONTACT_FAR_CM).sum()),
        "peak_median_cm": float(np.median(peak)),
    }
