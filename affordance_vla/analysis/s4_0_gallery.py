"""Which episodes of the S4-0 evaluation are drawn, and which moments of an episode are shown (AFFO-62).

The rule is fixed here, before any result is looked at (it is repeated in the notebook):
  1. every cell: its first FIRST_PER_CELL episodes in seed order (index 0, 1, ...), whatever happened;
  2. every cell except the seen one: the episodes the policy solved in the seen cell and failed in this cell (same
     seed), the lowest indices first, at most MAX_FLIPS per cell;
  3. every drawn episode of a non-seen cell is drawn next to the seen cell's episode of the same seed.
Key moments of an episode (from the recorded track, no result needed): approach (first step the gripper is within
APPROACH_M of the part, else a third of the way in), contact (closest approach of gripper and part), after contact
(halfway between contact and the end), end.
"""
from __future__ import annotations

from typing import Any

import numpy as np

FIRST_PER_CELL = 4
MAX_FLIPS = 8
APPROACH_M = 0.25
MOMENTS = ("approach", "contact", "after contact", "end")


def select_episodes(rows: list[dict], labels_by_platform: dict[str, list[str]]) -> dict[tuple[str, int], str]:
    """{(cell, index): why it is drawn}; seen-cell partners of drawn episodes are included (reason `partner`)."""
    result = {(r["condition"], r["index"]): bool(r["success"]) for r in rows}
    chosen: dict[tuple[str, int], str] = {}
    for labels in labels_by_platform.values():
        seen = labels[0]
        indices = sorted({i for (c, i) in result if c == labels[0]})
        for label in labels:
            for index in sorted({i for (c, i) in result if c == label})[:FIRST_PER_CELL]:
                chosen.setdefault((label, index), f"first {FIRST_PER_CELL}")
            if label == seen:
                continue
            flips = [i for i in indices if result.get((seen, i)) and result.get((label, i)) is False]
            for index in flips[:MAX_FLIPS]:
                chosen[(label, index)] = "seen solved, this failed" if (label, index) not in chosen else \
                    f"first {FIRST_PER_CELL} and seen solved, this failed"
        for (label, index) in [k for k in chosen if k[0] != seen and k[0] in labels]:
            if (seen, index) in result:
                chosen.setdefault((seen, index), "partner")
    return chosen


def key_steps(eef: np.ndarray, part: np.ndarray) -> dict[str, int]:
    """Environment steps of the four moments (see the module docstring); `eef` (T,3) and `part` (T,>=3), world frame."""
    distance = np.linalg.norm(np.asarray(eef) - np.asarray(part)[:, :3], axis=1)
    last = len(distance) - 1
    near = np.flatnonzero(distance <= APPROACH_M)
    approach = int(near[0]) if len(near) else last // 3
    contact = int(np.argmin(distance))
    approach = min(approach, contact)
    after = (contact + last) // 2
    return {"approach": approach, "contact": contact, "after contact": max(after, contact), "end": last}


def episode_table(rows: list[dict], chosen: dict[tuple[str, int], str]) -> list[dict[str, Any]]:
    """One line per recorded episode: id, cell, what was built, outcome, whether (and why) it is drawn."""
    out = []
    for r in sorted(rows, key=lambda r: (r["condition"], r["index"])):
        built = r.get("built", {})
        what = built.get("handle") or "/".join(
            f"{v}" for k, v in built.get("objects", {}).items() if k in ("obj",)) or "-"
        scale = built.get("object_scale")
        if isinstance(scale, list) and len(set(round(x, 6) for x in scale)) > 1:
            what += " x[" + ",".join(f"{x:.2f}" for x in scale) + "]"
        key = (r["condition"], r["index"])
        out.append({"id": f"{r['condition']}#{r['index']:02d}", "cell": r["condition"], "index": r["index"],
                    "seed": r["seed"], "what": what, "outcome": "success" if r["success"] else "fail",
                    "drawn": key in chosen, "why": chosen.get(key, "")})
    return out
