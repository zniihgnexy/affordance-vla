"""Per-kind templates of where to act, for the instances nobody demonstrated (AFFO-52, S1-1 v3; adapter side, no sim).

The demonstrations name one target per scene; the maps must label every instance of the labelled kinds that is in view.
For those the contact point, the closing line and the approach are placed from a template of the kind, fitted on the
`pretrain` demonstrations: the median contact point in the part's frame, the dominant closing line, the mean approach.
Frames: the part body's rotation; the origin is the body origin (drawer and door handles) or the joint anchor (stove
knobs: the body origin is far from the knob, AFFO-18). Objects: the object body's frame, one template per category.
A target made from a template has `source = "template"`; the demonstrated one has `source = "demo"`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

KNOB_KIND = "knob"
MIN_EVENTS = 3  # a kind or category needs this many demonstrations to have a template


def line_mean(vectors: np.ndarray) -> np.ndarray:
    """The unit line (sign arbitrary, fixed so the largest component is positive) closest to all given directions."""
    v = np.asarray(vectors, float)
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    top = np.linalg.eigh(v.T @ v)[1][:, -1]
    return top if top[np.argmax(np.abs(top))] > 0 else -top


def vector_mean(vectors: np.ndarray) -> np.ndarray:
    """The mean unit vector of directions that share a sign convention (flipped towards the first)."""
    v = np.asarray(vectors, float)
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    v = np.where((v @ v[0])[:, None] < 0, -v, v)
    m = v.mean(0)
    return m / np.linalg.norm(m)


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(min(1.0, abs(float(a @ b))))))


def _summary(p: np.ndarray, closing: np.ndarray, approach: np.ndarray) -> dict:
    """The template of one kind from its demonstrations, in the part's frame, and how widely they scatter."""
    p_med = np.median(p, axis=0)
    line, appr = line_mean(closing), vector_mean(approach)
    return {
        "n": len(p),
        "p_local": p_med.tolist(),
        "closing_local": line.tolist(),
        "approach_local": appr.tolist(),
        "p_spread_cm_median": float(np.median(np.linalg.norm(p - p_med, axis=1)) * 100),
        "closing_spread_deg_median": float(np.median([_angle_deg(c / np.linalg.norm(c), line) for c in closing])),
        "approach_spread_deg_median": float(np.median([_angle_deg(a / np.linalg.norm(a), appr) for a in approach])),
    }


def part_sample(event: dict, kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(p, closing, approach) of a part event in the part's frame (origin: body origin, or joint anchor for knobs)."""
    rot = np.asarray(event["part_rot"], float).reshape(3, 3)
    origin = np.asarray(event["joint_anchor"] if kind == KNOB_KIND else event["part_pos"], float)
    pts = event.get("points")
    p_world = np.mean(pts, axis=0) if pts else np.asarray(event["grasp_centre"], float)
    ee = np.asarray(event["ee_rot"], float).reshape(3, 3)
    return rot.T @ (p_world - origin), rot.T @ ee[:, 0], rot.T @ ee[:, 2]


def object_sample(event: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rot = np.asarray(event["obj_rot"], float).reshape(3, 3)
    ee = np.asarray(event["ee_rot"], float).reshape(3, 3)
    p = rot.T @ (np.asarray(event["grasp_centre"], float) - np.asarray(event["obj_pos"], float))
    return p, rot.T @ ee[:, 0], rot.T @ ee[:, 2]


def fit_group(samples: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> dict | None:
    if len(samples) < MIN_EVENTS:
        return None
    p, c, a = (np.array(x) for x in zip(*samples))
    return _summary(p, c, a)


def fit_all(part_events: dict[str, list[dict]], object_events: dict[str, list[dict]], source: dict) -> dict:
    """{"parts": {kind: template}, "objects": {category: template}, "source": ...} from lists of extraction events."""
    parts = {k: fit_group([part_sample(e, k) for e in ev]) for k, ev in part_events.items()}
    objects = {c: fit_group([object_sample(e) for e in ev]) for c, ev in sorted(object_events.items())}
    return {
        "version": 1,
        "source": source,
        "parts": {k: v for k, v in parts.items() if v},
        "objects": {k: v for k, v in objects.items() if v},
    }


def load_templates(path: Path | str) -> dict:
    data = json.loads(Path(path).read_text())
    for group in ("parts", "objects"):
        for t in data[group].values():
            for key in ("p_local", "closing_local", "approach_local"):
                t[key] = np.asarray(t[key], float)
    return data
