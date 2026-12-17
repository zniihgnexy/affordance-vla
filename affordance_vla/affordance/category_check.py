"""The transfer check of a category model on instances it was not built from (AFFO-63; the check of AFFO-15 unchanged).

For every held-out instance and every grasp held on it, the model's field carried to that instance is judged by
`plan.transfer_check.grasp_outcomes`: landing (share of the grasp's contact weight in the best-scoring fifth of the
surface; the grasp lands at >= 0.5) and closing-axis error (angle between the grasp's closing line and the field's axis
where it scores highest in the grasp's contact set). The pass line is a landing rate >= 0.8 and a median axis error
< 20 degrees. Reported per instance and pooled; an instance that misses either is listed with which one it missed.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from affordance_vla.affordance.category import CategoryModel, InstanceGeometry
from affordance_vla.plan.interaction_labels import Grasp
from affordance_vla.plan.transfer_check import PASS_AXIS_DEG, PASS_LANDING, Outcomes, grasp_outcomes, summarise


def instance_outcomes(
    model: CategoryModel, geom: InstanceGeometry, grasps: Sequence[Grasp], robots: Sequence[np.ndarray] | None
) -> Outcomes:
    """Outcomes of every held grasp of one instance; a mug's ring window follows the robot of each grasp."""
    total = None
    for k, g in enumerate(grasps):
        carried = model.carried(geom, None if robots is None else robots[k])
        out = grasp_outcomes(carried, geom.surface, [g])  # Carried has .score and .axis, as CanonicalMap
        total = out if total is None else total + out
    if total is None:
        raise ValueError(f"{geom.name} has no held-out grasps")
    return total


def row(out: Outcomes) -> dict:
    r = summarise(out)
    miss = [n for n, ok in (("landing", r.landing_pass), ("axis", r.axis_pass)) if not ok]
    return {
        "grasps": r.grasps,
        "landing": r.landing_rate,
        "axis_deg": r.axis_error_median_deg,
        "passed": r.passed,
        "missed": miss,
        "untouched": r.untouched,
        "no_axis": r.no_axis,
    }


def report(outcomes: Mapping[str, Outcomes]) -> dict:
    """Per instance and pooled rows, plus the list of instances that fail the line and what they miss."""
    pooled = None
    for o in outcomes.values():
        pooled = o if pooled is None else pooled + o
    per = {k: row(o) for k, o in outcomes.items()}
    return {
        "line": {"landing": PASS_LANDING, "axis_deg": PASS_AXIS_DEG},
        "pooled": row(pooled) if pooled is not None else None,
        "per_instance": per,
        "failing": {k: v["missed"] for k, v in per.items() if not v["passed"]},
    }


def label_errors(
    model: CategoryModel, geom: InstanceGeometry, grasps: Sequence[Grasp], robots: Sequence[np.ndarray] | None
) -> dict[str, np.ndarray]:
    """What a plan would see (supplementary to the pass line): for each held grasp, the label the model gives this
    instance without knowing the grasp (`near` unset), against the grasp itself: the distance of the label's grasp
    centre to the grasp's centre (metres) and the angles (degrees) of its closing line and approach axis."""
    from affordance_vla.plan.interaction_labels import line_angle_deg

    centre, closing, approach = [], [], []
    for k, g in enumerate(grasps):
        t = model.target(geom, None if robots is None else robots[k])
        centre.append(float(np.linalg.norm(t.centre - g.centre)))
        closing.append(line_angle_deg(t.closing, g.closing))
        approach.append(float(np.degrees(np.arccos(np.clip(t.approach @ g.approach, -1.0, 1.0)))))
    return {"centre_m": np.array(centre), "closing_deg": np.array(closing), "approach_deg": np.array(approach)}


def label_summary(errs: Mapping[str, Mapping[str, np.ndarray]], within_m: float = 0.03) -> dict:
    """Per instance and pooled: median centre distance (cm), share within `within_m`, median closing / approach
    angle."""

    def one(e):
        return {
            "grasps": int(len(e["centre_m"])),
            "centre_cm_median": float(np.median(e["centre_m"]) * 100),
            "within_3cm": float(np.mean(e["centre_m"] <= within_m)),
            "closing_deg_median": float(np.median(e["closing_deg"])),
            "approach_deg_median": float(np.median(e["approach_deg"])),
        }

    pooled = {k: np.concatenate([e[k] for e in errs.values()]) for k in ("centre_m", "closing_deg", "approach_deg")}
    return {"pooled": one(pooled), "per_instance": {k: one(e) for k, e in errs.items()}}


def shape_params(points: np.ndarray, up: np.ndarray | None = None) -> dict:
    """Size of an instance from its surface points (body frame, metres): `height_m` along `up` (mug; the largest extent
    of a part otherwise), `length_m` the longest horizontal extent (mug: body plus handle; handle: its length) and
    `width_m` the extent across it. A mug's `handle_reach_m` is how far the handle sticks out beyond the body."""
    pts = np.asarray(points, float)
    up = np.array([0.0, 0.0, 1.0]) if up is None else np.asarray(up, float) / np.linalg.norm(up)
    height = float(np.ptp(pts @ up))
    flat = pts - np.outer(pts @ up, up)
    centred = flat - flat.mean(0)
    axis = np.linalg.svd(centred, full_matrices=False)[2][0]
    along, across = centred @ axis, centred @ np.cross(up, axis)
    return {
        "height_m": height,
        "length_m": float(np.ptp(along)),
        "width_m": float(np.ptp(across)),
        "handle_reach_m": float(max(along.max(), -along.min()) - 0.5 * np.ptp(across)),
    }
