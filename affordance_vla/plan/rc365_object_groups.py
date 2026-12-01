"""Action-type groups of the grasped objects (AFFO-36): which object categories count as one kind of grasp.

Two rules, both decided from the extraction's counts and the object surfaces only, never from check results:
- `category`: a category with at least `min_events` pretrain grasp events is a group of its own; the rest are
  grouped as `other` (too few events to be checked);
- `shape`: a category is `elongated`, `flat`, `compact_small` or `compact_large` by the principal spreads s1 >= s2 >= s3
  (standard deviations of its surface points) of its instances, median over the instances: elongated when
  s2 / s1 < `elongated_below`, else flat when s3 / s2 < `flat_below`, else compact, small when s1 < `small_below` (m).
A mug is never grouped here: the checks split it into handle and body grasps. Only numpy is used.
"""

from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np


def spreads(points: np.ndarray) -> np.ndarray:
    """Standard deviations of a point cloud along its principal axes, largest first (3,)."""
    centred = points - points.mean(axis=0)
    return np.sqrt(np.maximum(np.linalg.eigvalsh(centred.T @ centred / len(points))[::-1], 0))


def category_shapes(spreads_by_instance: dict[str, np.ndarray], category_of: dict[str, str]) -> dict[str, dict]:
    """Median of s2/s1, s3/s2 and s1 over the instances of every category."""
    found: dict[str, list[np.ndarray]] = defaultdict(list)
    for instance, s in spreads_by_instance.items():
        found[category_of[instance]].append(s)
    return {
        cat: {
            "ratio21": float(np.median([s[1] / s[0] for s in ss])),
            "ratio32": float(np.median([s[2] / s[1] for s in ss])),
            "spread1_m": float(np.median([s[0] for s in ss])),
            "instances": len(ss),
        }
        for cat, ss in found.items()
    }


def shape_group(stats: dict, elongated_below: float, flat_below: float, small_below: float) -> str:
    if stats["ratio21"] < elongated_below:
        return "elongated"
    if stats["ratio32"] < flat_below:
        return "flat"
    return "compact_small" if stats["spread1_m"] < small_below else "compact_large"


def shape_groups(shapes: dict[str, dict], elongated_below: float, flat_below: float, small_below: float) -> dict:
    return {c: shape_group(s, elongated_below, flat_below, small_below) for c, s in shapes.items() if c != "mug"}


def category_groups(events: list[dict], min_events: int, split: str = "pretrain") -> dict[str, str]:
    """{category: group}: the category itself when it has `min_events` events in `split`, else 'other'."""
    counts = Counter(e["category"] for e in events if e["split"] == split)
    every = {e["category"] for e in events}
    return {c: (c if counts[c] >= min_events else "other") for c in sorted(every) if c != "mug"}
