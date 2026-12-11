"""Ground-truth plan statistics of the pretrain demonstrations (AFFO-20): what the evaluation's plan is made from.

For every task: the base-frame means of the approach direction, the closing line and (parts) the motion and turn axis;
for part tasks the gripper position at the touch relative to the joint anchor, in the touched body's orientation
(`offset`, the part frame: parts stand somewhere else in every kitchen, the part frame does not move with it) and the
majority sign of the joint change; for pick tasks, per object category, the gripper position at the grasp in the
object's body frame (`offsets`; the body frame of an object is the frame its grasps were recorded in, see
`rc365_events.py`).
Only numpy is used.
"""
from __future__ import annotations

import numpy as np

from affordance_vla.plan.rc365_plan import canonical_line, unit

MIN_CATEGORY_DEMOS = 3  # a category with fewer grasps has no statistics: the plan falls back to the object centre


def axial_mean(lines: np.ndarray) -> np.ndarray:
    """The unit line closest to all the given lines (undirected): the top eigenvector of sum v v^T, sign-fixed."""
    lines = np.asarray(lines, dtype=float)
    return canonical_line(np.linalg.eigh(lines.T @ lines)[1][:, -1])


def direction_mean(vectors: np.ndarray) -> np.ndarray:
    """The unit mean direction of the vectors that are set (zeros when none is)."""
    vectors = np.asarray(vectors, dtype=float)
    set_ = vectors[np.linalg.norm(vectors, axis=1) > 0]
    return unit(set_.mean(axis=0)) if len(set_) else np.zeros(3)


def task_directions(approach, closing, motion, turn) -> dict:
    """Base-frame means of the per-demonstration unit vectors of one task."""
    return {"approach": direction_mean(approach).tolist(), "closing": axial_mean(closing).tolist(),
            "motion": direction_mean(motion).tolist(), "turn": direction_mean(turn).tolist()}


# the point part offsets are measured from: the joint anchor or the touched body's origin
REFERENCES = ("anchor", "body")


def part_offset(event: dict, reference: str = "anchor") -> np.ndarray:
    """Gripper position at the touch relative to the joint anchor (or the touched body's origin), in that body's
    orientation (3,). A stove knob's body origin is far from the knob (AFFO-18): there the anchor is the reference."""
    rot = np.asarray(event["part_rot"], dtype=float).reshape(3, 3)
    origin = event["joint_anchor"] if reference == "anchor" else event["part_pos"]
    return rot.T @ (np.asarray(event["ee_pos"], dtype=float) - np.asarray(origin, dtype=float))


def best_reference(events: list[dict]) -> str:
    """The reference with the smaller scatter of the offsets over the demonstrations."""
    scatter = {r: float(np.linalg.norm(np.std([part_offset(e, r) for e in events], axis=0))) for r in REFERENCES}
    return min(scatter, key=scatter.get)


def object_offset(event: dict) -> np.ndarray:
    """Gripper position at the grasp in the object's body frame (3,)."""
    rot = np.asarray(event["obj_rot"], dtype=float).reshape(3, 3)
    return rot.T @ (np.asarray(event["ee_pos"], dtype=float) - np.asarray(event["obj_pos"], dtype=float))


def category_offsets(rows: list[tuple[str, np.ndarray]]) -> dict:
    """{category: {offset (mean), std, n}} of (category, offset) rows; categories with too few grasps are left out."""
    by_category: dict[str, list[np.ndarray]] = {}
    for category, offset in rows:
        by_category.setdefault(category, []).append(offset)
    return {c: {"offset": np.mean(v, axis=0).tolist(), "std": np.std(v, axis=0).tolist(), "n": len(v)}
            for c, v in sorted(by_category.items()) if len(v) >= MIN_CATEGORY_DEMOS}
