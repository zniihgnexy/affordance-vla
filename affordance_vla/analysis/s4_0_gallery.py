"""Which episodes of the S4-0 evaluation are drawn, and which moments of an episode are shown (AFFO-62).

The rule is fixed here, before any result is looked at (it is repeated in the notebook):
  1. every cell: its first FIRST_PER_CELL episodes in seed order (index 0, 1, ...), whatever happened;
  2. every cell except the seen one: the episodes the policy solved in the seen cell and failed in this cell (same
     seed), the lowest indices first, at most MAX_FLIPS per cell;
  3. every drawn episode of a non-seen cell is drawn next to the seen cell's episode of the same seed.
Added after the evaluation: the "seen solved, this failed" episodes are taken only where the cell has the seen cell's
kitchen (layout and style, see s4_0_kitchen_match); a drawn episode whose kitchen differs says so in its reason.
Key moments of an episode (from the recorded track, no result needed): approach (first step the gripper is within
APPROACH_M of the part, else a third of the way in), contact (closest approach of gripper and part), after contact
(AFTER_CONTACT_STEPS = 1 s later, at most the end), end.

Full pages (panels A, F, G and a video, the review standard v1 of AFFO-49): at most PAGES_MAX per cell, chosen by
`select_pages`: the first PAGES_FIRST episodes of the cell in seed order, then the episodes the seen cell solved and
this cell failed (lowest index first) until PAGES_MAX. They are a subset of `select_episodes`. Every episode also
gets a row on the all-episode thumbnail pages.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from affordance_vla.analysis.s4_0_kitchen_match import kitchen_differs

FIRST_PER_CELL = 4
MAX_FLIPS = 8
APPROACH_M = 0.25
AFTER_CONTACT_STEPS = 20  # 1 s of simulated time (20 Hz control)
PAGES_FIRST = 2
PAGES_MAX = 4
MOMENTS = ("approach", "contact", "after contact", "end")


def _flag_kitchen(chosen: dict[tuple[str, int], str], differs: set[tuple[str, int]]) -> dict[tuple[str, int], str]:
    return {k: why + (" · kitchen differs from seen" if k in differs else "") for k, why in chosen.items()}


def select_episodes(rows: list[dict], labels_by_platform: dict[str, list[str]]) -> dict[tuple[str, int], str]:
    """{(cell, index): why it is drawn}; seen-cell partners of drawn episodes are included (reason `partner`)."""
    result = {(r["condition"], r["index"]): bool(r["success"]) for r in rows}
    differs = kitchen_differs(rows, labels_by_platform)
    chosen: dict[tuple[str, int], str] = {}
    for labels in labels_by_platform.values():
        seen = labels[0]
        indices = sorted({i for (c, i) in result if c == labels[0]})
        for label in labels:
            for index in sorted({i for (c, i) in result if c == label})[:FIRST_PER_CELL]:
                chosen.setdefault((label, index), f"first {FIRST_PER_CELL}")
            if label == seen:
                continue
            flips = [i for i in indices if result.get((seen, i)) and result.get((label, i)) is False
                     and (label, i) not in differs]
            for index in flips[:MAX_FLIPS]:
                chosen[(label, index)] = "seen solved, this failed" if (label, index) not in chosen else \
                    f"first {FIRST_PER_CELL} and seen solved, this failed"
        for (label, index) in [k for k in chosen if k[0] != seen and k[0] in labels]:
            if (seen, index) in result:
                chosen.setdefault((seen, index), "partner")
    return _flag_kitchen(chosen, differs)


def select_pages(rows: list[dict], labels_by_platform: dict[str, list[str]]) -> dict[tuple[str, int], str]:
    """{(cell, index): why} of the full pages: first PAGES_FIRST, then seen-solved-this-failed, PAGES_MAX per cell."""
    result = {(r["condition"], r["index"]): bool(r["success"]) for r in rows}
    differs = kitchen_differs(rows, labels_by_platform)
    chosen: dict[tuple[str, int], str] = {}
    for labels in labels_by_platform.values():
        seen = labels[0]
        for label in labels:
            indices = sorted(i for (c, i) in result if c == label)
            picked = {i: f"first {PAGES_FIRST}" for i in indices[:PAGES_FIRST]}
            if label != seen:
                flips = [i for i in indices if result.get((seen, i)) and result[(label, i)] is False
                         and (label, i) not in differs]
                for i in flips:
                    if len(picked) >= PAGES_MAX:
                        break
                    picked.setdefault(i, "seen solved, this failed")
            chosen.update({(label, i): why for i, why in picked.items()})
    return _flag_kitchen(chosen, differs)


def key_steps(eef: np.ndarray, part: np.ndarray) -> dict[str, int]:
    """Environment steps of the four moments (see the module docstring); `eef` (T,3) and `part` (T,>=3), world frame."""
    distance = np.linalg.norm(np.asarray(eef) - np.asarray(part)[:, :3], axis=1)
    last = len(distance) - 1
    near = np.flatnonzero(distance <= APPROACH_M)
    approach = int(near[0]) if len(near) else last // 3
    contact = int(np.argmin(distance))
    approach = min(approach, contact)
    return {"approach": approach, "contact": contact, "after contact": min(contact + AFTER_CONTACT_STEPS, last),
            "end": last}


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
