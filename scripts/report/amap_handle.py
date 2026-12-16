"""The demonstrated handle grasps of the affordance-map report (AFFO-81, section 8): numbers and the choice of four examples.

Source: `inputs/handle_demos/grasps.json` (one row per demonstrated grasp of the 12 mugs that built the template: contact point, grasp
centre, closing and approach, in the mug's upright metric frame and in the template's category frame) and `mugs.npz` (a surface per mug).
A grasp counts as a *handle* grasp if its contact is on the handle (category x beyond the body, |y| < 0.6: the region the read-out
searches); the rest touch the body wall. The *height on the handle* of a handle grasp is t = (z - z_low) / (z_high - z_low) of its own
mug's handle (0 = bottom of the handle, 1 = top), so mugs of different size are comparable; *lower half* means t < 0.5.
"""

from __future__ import annotations

import json
from functools import lru_cache

import amap_data as D
import numpy as np

DEMOS = D.INPUTS / "handle_demos"
LOWER_HALF = 0.5


@lru_cache(maxsize=1)
def load() -> dict:
    rows = json.loads((DEMOS / "grasps.json").read_text())
    surf = np.load(DEMOS / "mugs.npz")
    return {"rows": rows["rows"], "template_grasps": rows["template_grasps"], "surfaces": {k: surf[k] for k in surf.files}}


def height_on_handle(row: dict) -> float:
    lo, hi = row["handle_z_range_cat"]
    return (row["contact_cat"][2] - lo) / (hi - lo)


def handle_rows() -> list[dict]:
    return [r for r in load()["rows"] if r["on_handle"]]


def numbers() -> dict:
    rows, hand = load()["rows"], handle_rows()
    t = np.array([height_on_handle(r) for r in hand])
    z = np.array([r["contact_cat"][2] for r in hand])
    zmid = np.array([sum(r["handle_z_range_cat"]) / 2 for r in hand])
    width = np.array([r["hold_width_m"] for r in rows if r["hold_width_m"] is not None])
    return {
        "demo_grasps": len(rows), "handle_grasps": len(hand), "body_grasps": len(rows) - len(hand), "mugs": len({r["mug"] for r in rows}),
        "lower_half_share": float((t < LOWER_HALF).mean()), "lower_half_count": int((t < LOWER_HALF).sum()),
        "t_median": float(np.median(t)), "t_quartiles": np.percentile(t, [25, 75]).tolist(),
        "t_min": float(t.min()), "t_max": float(t.max()),
        "z_median": float(np.median(z)), "z_handle_mid": float(np.median(zmid)),
        "hold_width_cm": (100 * float(np.median(width)), 100 * float(width.min()), 100 * float(width.max())),
        "below_third": float((t < 1 / 3).mean()),
    }  # fmt: skip


def pick_four() -> list[dict]:
    """The four examples of Figure 7, by a rule written before the figure was drawn (handle grasps only; ties by episode number):
    the lowest grasp on the handle, the one closest to the median height, the highest, and the grasp closest to the median height on
    the handle of another mug (the mug other than the median one that has the most handle grasps)."""
    hand = sorted(handle_rows(), key=lambda r: (r["episode"], r["step"]))
    t = np.array([height_on_handle(r) for r in hand])
    med = float(np.median(t))
    lowest, highest = hand[int(np.argmin(t))], hand[int(np.argmax(t))]
    median = hand[int(np.argmin(np.abs(t - med)))]
    counts: dict[str, int] = {}
    for r in hand:
        if r["mug"] != median["mug"]:
            counts[r["mug"]] = counts.get(r["mug"], 0) + 1
    other = max(sorted(counts), key=lambda m: counts[m])
    other_rows = [(abs(height_on_handle(r) - med), r["episode"], r) for r in hand if r["mug"] == other]
    chosen = [("lowest on the handle", lowest), ("median height", median), ("highest on the handle", highest), ("another mug, median height", min(other_rows, key=lambda x: x[:2])[2])]
    return [{"why": why, "t": height_on_handle(r), **r} for why, r in chosen]


def handle_mask_m(points: np.ndarray, radius: float) -> np.ndarray:
    """Which points of a mug surface (upright metric frame) belong to the handle: beyond 1.05 radii towards +x, |y| < 0.6 radii."""
    return (points[:, 0] / radius > 1.05) & (np.abs(points[:, 1]) / radius < 0.6)
