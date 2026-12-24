"""Does the written training data carry the plan this episode was executed with? (AFFO-90, S7-2; numpy only)

The LeRobot bundle (`category_labels/episode_XXXXXX.npz`) and the plan tables (`plans_cf/<task>/episode_XXXXXX.npz`) are
written once and never overwritten, so a bundle assembled before the plan was fixed keeps the old direction without
any error. `plan_row` compares one bundle label with the commanded direction of its sample record (world frame, turned
into the base frame at the event step) and with the plan table row; `summary` is the per-run verdict.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from affordance_vla.affordance.direction_plan import COMMANDED_SOURCE

EVENT_KEYS = ("event_closing", "event_approach", "template_closing", "template_approach")
TOLERANCE_DEG = 1e-6


def vector_angle_deg(a, b) -> float:
    """Angle between two vectors, 0..180 deg; atan2 form, so it stays exact near 0 deg (arccos does not)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)))


def line_angle_deg(a, b) -> float:
    """Angle between two undirected lines, 0..90 deg."""
    angle = vector_angle_deg(a, b)
    return min(angle, 180.0 - angle)


def plan_row(bundle: Mapping, table: Mapping, plan_world: Mapping, base_rot: np.ndarray) -> dict:
    """One episode: bundle label vs the commanded direction in the base frame, and vs the plan table row."""
    rot = np.asarray(base_rot, float)
    return {
        "closing_deg": line_angle_deg(bundle["closing"], rot.T @ np.asarray(plan_world["closing"], float)),
        "approach_deg": vector_angle_deg(bundle["approach"], rot.T @ np.asarray(plan_world["approach"], float)),
        "table_closing_deg": line_angle_deg(table["closing"], bundle["closing"]),
        "table_approach_deg": vector_angle_deg(table["approach"], bundle["approach"]),
        "plan_source": str(bundle["plan_source"]) if "plan_source" in bundle else "(none)",
        "has_event_keys": all(k in bundle for k in EVENT_KEYS),
    }


def summary(rows: Sequence[Mapping], length_mismatch: int = 0) -> dict:
    """Maxima over the episodes and the pass / fail of the four checks (tolerance 1e-6 deg)."""
    worst = {
        k: max((r[k] for r in rows), default=None)
        for k in ("closing_deg", "approach_deg", "table_closing_deg", "table_approach_deg")
    }
    sources = sorted({r["plan_source"] for r in rows})
    out = {
        "n": len(rows),
        "max_deg": worst,
        "plan_source": sources,
        "episodes_without_event_keys": sum(not r["has_event_keys"] for r in rows),
        "length_mismatch": length_mismatch,
    }
    out["passed"] = bool(
        rows
        and all(v <= TOLERANCE_DEG for v in worst.values())
        and sources == [COMMANDED_SOURCE]
        and out["episodes_without_event_keys"] == 0
        and length_mismatch == 0
    )
    return out
