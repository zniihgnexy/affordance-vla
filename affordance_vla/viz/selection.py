"""Which samples the stage-2 figures show, chosen by rules written down in advance (not by looking at pictures).

The pool is the dense head's seed-0 rows for the demonstrated target of the main frame on unseen kitchens and unseen
instances, seen in both views. One sample per type: the first in name order for which the head decoded something (so
there is a candidate to draw); whether that candidate hits is not used. The gallery: seeded random picks among the hits
and among the misses. The failure type of a miss is read from the evaluation row alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FOUND_M = 0.03


def type_of(kind: str) -> str:
    return "object" if str(kind).startswith("object:") else str(kind)


def failure_type(r: dict) -> str:
    """'hit', 'target missed' (no candidate within 10 cm of the target), 'wrong target' (the instruction's choice is
    another instance), 'depth wrong' (along-ray error larger than the error across the image) or 'position off'."""
    if r.get("found") == 1:
        return "hit"
    if not r.get("decoded"):
        return "target missed"
    if r.get("named_top") == 0:
        return "wrong target"
    along = abs(float(r["depth_along_ray_m"]))
    across = float(np.sqrt(max(float(r["contact_m"]) ** 2 - along**2, 0.0)))
    return "depth wrong" if along > across else "position off"


def pool_of(rows: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    p = rows[
        (rows["head"] == "dense")
        & (rows["seed"] == cfg["seed"])
        & (rows["split"] == cfg["split"])
        & (rows["named"] == 1)
        & (rows["source"] == "demo")
        & (rows["views_on_target"] == 2)
    ]
    p = p.assign(type=[type_of(k) for k in p["kind"]], failure=[failure_type(r) for r in p.to_dict("records")])
    return p.sort_values("sample").reset_index(drop=True)


def select_samples(rows: pd.DataFrame, cfg: dict) -> list[dict]:
    pool = pool_of(rows, cfg)
    picks: list[dict] = []
    seen: set[str] = set()

    def add(r, role):
        if r["sample"] in seen:
            for p in picks:
                if p["sample"] == r["sample"]:
                    p["roles"].append(role)
            return
        seen.add(r["sample"])
        picks.append(
            {
                "sample": r["sample"],
                "roles": [role],
                "type": r["type"],
                "kind": r["kind"],
                "task": r["task"],
                "failure": r["failure"],
                "contact_m": None if pd.isna(r["contact_m"]) else float(r["contact_m"]),
                "along_ray_m": None if pd.isna(r["depth_along_ray_m"]) else float(r["depth_along_ray_m"]),
                "pixel_px": None if pd.isna(r["pixel_px"]) else float(r["pixel_px"]),
            }
        )

    for t in cfg["types"]:
        cand = pool[(pool["type"] == t) & pool["decoded"].astype(bool)]
        if len(cand):
            add(cand.iloc[0], f"type:{t}")
    rng = np.random.default_rng(cfg["gallery"]["rng_seed"])
    for name, mask, n in (
        ("hit", pool["failure"] == "hit", cfg["gallery"]["hits"]),
        ("fail", pool["failure"] != "hit", cfg["gallery"]["fails"]),
    ):
        sub = pool[mask]
        for k in rng.choice(len(sub), size=min(n, len(sub)), replace=False):
            add(sub.iloc[int(k)], f"gallery:{name}")
    return picks
