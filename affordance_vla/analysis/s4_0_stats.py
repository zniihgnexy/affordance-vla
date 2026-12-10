"""Success per cell, paired difference to the seen cell, and the S4-0 gate (AFFO-62).

Rows are the episode records of `episodes.jsonl` (`task`, `condition` = cell label such as `M_tall_thin`, `index`,
`success`). Within a platform every cell uses the same seeds, so episode i of a cell is paired with episode i of the
seen cell; the pair difference is `seen - cell` (positive = the cell is harder). The interval is a bootstrap over scenes
(indices are resampled with replacement, both members of a pair together).
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from affordance_vla.analysis.rc365_stats import wilson

DROP_GATE = 0.15      # a cell passes when the base policy is at least this much below "seen" ...
BOOTSTRAPS = 10_000   # ... and the paired interval excludes 0


def outcomes(rows: Iterable[dict], label: str) -> dict[int, bool]:
    return {r["index"]: bool(r["success"]) for r in rows if r["condition"] == label}


def cell_rate(rows: list[dict], label: str) -> dict[str, Any]:
    results = outcomes(rows, label)
    wins, n = sum(results.values()), len(results)
    return {"n": n, "wins": wins, "rate": wins / n if n else None, "wilson95": [round(x, 3) for x in wilson(wins, n)]}


def paired_drop(rows: list[dict], seen: str, cell: str, seed: int = 0) -> dict[str, Any]:
    """`seen - cell` over the episodes both have, with a bootstrap 95 % interval and the discordant counts."""
    a, b = outcomes(rows, seen), outcomes(rows, cell)
    common = sorted(set(a) & set(b))
    diff = np.array([int(a[i]) - int(b[i]) for i in common], dtype=float)
    if not len(diff):
        return {"pairs": 0}
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(BOOTSTRAPS, len(diff)))].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "pairs": len(common), "drop": float(diff.mean()), "ci95": [round(float(low), 3), round(float(high), 3)],
        "seen_only": int((diff == 1).sum()), "cell_only": int((diff == -1).sum()),
        "both": int(sum(a[i] and b[i] for i in common)), "neither": int(sum(not a[i] and not b[i] for i in common)),
    }


def platform_summary(rows: list[dict], platform: str, labels: list[str]) -> dict[str, Any]:
    """Rates and paired drops of one platform's cells (`labels[0]` must be the seen cell) and whether it passes."""
    seen = labels[0]
    cells = {}
    for label in labels:
        entry = cell_rate(rows, label)
        if label != seen:
            entry["vs_seen"] = paired_drop(rows, seen, label)
        cells[label] = entry
    passing = [
        label for label, entry in cells.items()
        if "vs_seen" in entry and entry["vs_seen"].get("pairs") and entry["vs_seen"]["drop"] >= DROP_GATE
        and entry["vs_seen"]["ci95"][0] > 0
    ]
    return {"platform": platform, "seen": seen, "cells": cells, "passing_cells": passing, "passes": bool(passing)}


def gate(rows: list[dict], labels_by_platform: dict[str, list[str]]) -> dict[str, Any]:
    platforms = {p: platform_summary(rows, p, labels) for p, labels in labels_by_platform.items()}
    return {"drop_gate": DROP_GATE, "platforms": platforms, "passes": all(v["passes"] for v in platforms.values())}


def markdown(summary: dict[str, Any]) -> str:
    lines = ["| cell | n | success (Wilson 95 %) | drop vs seen (paired, bootstrap 95 %) | seen only / cell only |",
             "|---|---|---|---|---|"]
    for platform in summary["platforms"].values():
        for label, entry in platform["cells"].items():
            lo, hi = entry["wilson95"]
            rate = f"{entry['wins']}/{entry['n']} = {entry['rate']:.0%} ({lo:.0%}-{hi:.0%})"
            paired = entry.get("vs_seen")
            if paired and paired.get("pairs"):
                low, high = (x * 100 for x in paired["ci95"])
                drop = f"{paired['drop'] * 100:+.1f} pt ({low:+.1f} .. {high:+.1f})"
                flips = f"{paired['seen_only']} / {paired['cell_only']}"
            else:
                drop, flips = "-", "-"
            lines.append(f"| {label} | {entry['n']} | {rate} | {drop} | {flips} |")
    return "\n".join(lines)
