"""Numbers of S7-2 (same contact point, different directions) from the attempt records (numpy, no simulator).

An attempt row (`scripts/affordance/s7_2_gen_directions.py`) has `source_episode` (the scene), `variant`, `kept` (a
success of the environment's task check, replayed), `reason` (`ok` or the failure class), `plan_world.closing` (the
commanded closing line in the world frame) and the angles between the commanded and the executed directions. The mug
stands still until the gripper closes, so the commanded closing lines of two variants of one scene are comparable in the
world frame.
"""

from __future__ import annotations

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from affordance_vla.affordance.record import line_angle_deg


def load_attempts(out: Path) -> list[dict]:
    """Every attempt row of a run folder (`<out>/counterfactual/attempts/episode_*.json`)."""
    return [r for p in sorted((out / "counterfactual/attempts").glob("*.json")) for r in json.loads(p.read_text())]


def per_variant(rows: list[dict]) -> dict[str, dict]:
    """Per variant: attempts, kept, and the failure classes (`ok` is a kept success)."""
    out: dict[str, dict] = {}
    for r in rows:
        d = out.setdefault(r["variant"], {"tried": 0, "kept": 0, "reasons": Counter()})
        d["tried"] += 1
        d["kept"] += int(bool(r.get("kept")))
        d["reasons"][r["reason"]] += 1
    return {k: {**v, "reasons": dict(v["reasons"])} for k, v in out.items()}


def reasons_total(rows: list[dict]) -> dict[str, int]:
    return dict(Counter(r["reason"] for r in rows))


def scene_pairs(rows: list[dict]) -> dict[int, list[tuple[str, str, float]]]:
    """Per scene with at least two kept variants: every pair of them with the angle (degrees, 0 to 90) between their
    commanded closing lines."""
    kept: dict[int, list[dict]] = {}
    for r in rows:
        if r.get("kept"):
            kept.setdefault(r["source_episode"], []).append(r)
    out = {}
    for ep, rs in kept.items():
        pairs = [
            (a["variant"], b["variant"], float(line_angle_deg(a["plan_world"]["closing"], b["plan_world"]["closing"])))
            for a, b in combinations(sorted(rs, key=lambda r: r["variant"]), 2)
        ]
        if pairs:
            out[ep] = pairs
    return out


def median_or_none(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def scene_summary(rows: list[dict], min_deg: float, tol_deg: float) -> dict:
    """The registered scene counts: scenes, scenes with a kept direction, with two kept directions, and with two kept
    directions whose closing lines differ by at least `min_deg` (minus `tol_deg` for numerical noise); the median of the
    closing-line differences of all pairs of kept directions in one scene, and of the largest pair of each scene."""
    scenes = {r["source_episode"] for r in rows}
    kept = {r["source_episode"] for r in rows if r.get("kept")}
    pairs = scene_pairs(rows)
    good = {ep for ep, ps in pairs.items() if any(a >= min_deg - tol_deg for _, _, a in ps)}
    every = [a for ps in pairs.values() for _, _, a in ps]
    return {
        "scenes": len(scenes),
        "scenes_with_a_kept_direction": len(kept),
        "scenes_with_two_kept_directions": len(pairs),
        "scenes_with_a_qualifying_pair": len(good),
        "share_with_a_qualifying_pair": len(good) / len(scenes) if scenes else None,
        "pairs": len(every),
        "pairs_qualifying": sum(1 for a in every if a >= min_deg - tol_deg),
        "pair_difference_median_all_pairs_deg": median_or_none(every),
        "pair_difference_median_largest_per_scene_deg": median_or_none(
            [max(a for _, _, a in ps) for ps in pairs.values()]
        ),
        "qualifying_scenes": sorted(good),
    }


# Sensitivity (added after the batch, at the first review): an episode counts as "pushed" when the mug was moved
# more than 1 cm or tilted more than 5 deg before the fingers closed, i.e. the contact point is no longer the same
# point in the world.
PUSHED_MOVE_M = 0.01
PUSHED_TILT_DEG = 5.0


def is_pushed(row: dict) -> bool:
    return bool(
        row.get("kept")
        and (row["mug_moved_before_close_m"] > PUSHED_MOVE_M or row["mug_tilt_before_close_deg"] > PUSHED_TILT_DEG)
    )


def without_pushed(rows: list[dict]) -> list[dict]:
    """The attempts with the kept-but-pushed ones marked as not kept (new dicts, the scenes stay the same)."""
    return [dict(r, kept=False) if is_pushed(r) else r for r in rows]


def variant_pair_counts(rows: list[dict]) -> dict[str, int]:
    """How many scenes had both variants of a pair kept (key `a|b`, variants sorted)."""
    return dict(Counter(f"{a}|{b}" for ps in scene_pairs(rows).values() for a, b, _ in ps))


def plan_vs_execution(rows: list[dict]) -> dict:
    """Angles between the commanded and the executed direction of the kept episodes, in degrees (the closing line
    measured on the two fingertips at the closing command, the approach axis of the hand, the path of the hand over the
    last steps before it)."""
    kept = [r for r in rows if r.get("kept")]
    out: dict = {"n": len(kept)}
    for key in ("closing_err_deg", "approach_err_deg", "path_err_deg"):
        v = np.array([r[key] for r in kept if r.get(key) is not None], float)
        v = v[~np.isnan(v)]
        out[key] = {"n": int(len(v))} | (
            {"median": float(np.median(v)), "p90": float(np.percentile(v, 90)), "max": float(v.max())} if len(v) else {}
        )
    return out


def verdicts(scene: dict, plan: dict, min_deg: float, tol_deg: float = 0.0) -> dict:
    """The three registered targets, each reached or not (no tuning): half of the scenes with a qualifying pair; the
    median pair difference at least `min_deg` (less `tol_deg`); the executed closing line off the plan's by at most a
    third of it."""
    share = scene["share_with_a_qualifying_pair"]
    median_pair = scene["pair_difference_median_all_pairs_deg"]
    err = plan["closing_err_deg"].get("median")
    return {
        "1_half_of_scenes_with_two_directions": {"value": share, "reached": bool(share is not None and share >= 0.5)},
        "2_median_pair_difference_at_least_min": {
            "value": median_pair,
            "reached": bool(median_pair is not None and median_pair >= min_deg - tol_deg),
        },
        "3_execution_error_at_most_a_third_of_the_difference": {
            "value": err,
            "limit": None if median_pair is None else median_pair / 3.0,
            "reached": bool(err is not None and median_pair is not None and err <= median_pair / 3.0),
        },
    }
