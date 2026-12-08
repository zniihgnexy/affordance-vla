"""What a map does not say, written down once per part or object kind: the template (AFFO-52, S1-1).

The dense maps carry where to act (p), how the fingers close (l, 2D, plus depth) and how the surface faces (a). They do
not carry how wide the gripper opens, where the part's joint is, how far it travels. Those fields of a decoded record
come from a template of the kind (drawer handle, door handle, knob, faucet handle, object:<category>) fitted on training
records: the median of the numbers, and the signed rule that gives the joint axis from quantities the map does carry
(`a` the approach direction or `up` the base frame's vertical). Everything a template supplies is marked
"template:<kind>" in `Record.provenance`, and the round-trip table reports it separately from what the map supplies.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from affordance_vla.affordance import geometry as geo
from affordance_vla.affordance.decode import Candidate, candidate_log
from affordance_vla.affordance.record import Grasp, Motion, Part, Record, unit

UP = np.array([0.0, 0.0, 1.0])
AXIS_RULES = (
    "a",
    "-a",
    "up",
    "-up",
)  # the signed joint axis (the direction the part moves, or the turn's right-hand axis)
JOINTS = ("slide", "hinge")


def axis_from_rule(rule: str, approach: np.ndarray, closing: np.ndarray | None = None) -> np.ndarray:
    """The signed joint axis (base frame) from a rule name, the decoded approach and closing line (an undirected
    line stored with a fixed sign: the rules "l" / "-l" take that sign, which carries no meaning, so they can fix the
    axis line but not its sense)."""
    approach = np.asarray(approach, float)
    line = approach if closing is None else np.asarray(closing, float)
    table = {"a": approach, "-a": -approach, "up": UP, "-up": -UP, "l": line, "-l": -line}
    return unit(table[rule])


def fit_templates(truths: list[Record]) -> dict:
    """Templates from training truth records (base frame, one grasp each): per kind the median opening, hold width,
    travel, joint range, joint type and the signed axis rule with the smallest median error. Kinds without a joint
    (objects) get no motion entry."""
    by_kind: dict[str, list[Record]] = {}
    for r in truths:
        by_kind.setdefault(r.part.role, []).append(r)
    out = {}
    for kind, rs in sorted(by_kind.items()):
        g = [r.grasps[0] for r in rs]
        t = {
            "n": len(rs),
            "width": float(np.median([x.width for x in g])),
            "hold_width": float(np.median([x.hold_width for x in g])),
        }
        moving = [r for r in rs if r.motion is not None]
        if moving:
            joint = max(JOINTS, key=lambda j: sum(r.motion.joint_type == j for r in moving))
            moving = [r for r in moving if r.motion.joint_type == joint]
            errs = {}
            for rule in AXIS_RULES:
                errs[rule] = float(
                    np.median(
                        [
                            geo.angle_deg(
                                axis_from_rule(rule, r.grasps[0].approach, r.grasps[0].closing),
                                np.asarray(r.motion.axis) * r.motion.open_sign,
                            )
                            for r in moving
                        ]
                    )
                )
            rule = min(errs, key=errs.get)
            t["motion"] = {
                "joint_type": joint,
                "axis_rule": rule,
                "axis_rule_median_error_deg": errs,
                "travel": float(np.median([abs(r.motion.q_target - r.motion.q) for r in moving])),
                "q_range": [float(np.median([r.motion.q_range[i] for r in moving])) for i in (0, 1)],
            }
        out[kind] = t
    return out


def save_templates(t: dict, path: Path | str) -> None:
    Path(path).write_text(json.dumps(t, indent=1))


def load_templates(path: Path | str) -> dict:
    return json.loads(Path(path).read_text())


MAP_FIELDS = {
    "point": "map: layer 1 score peak + depth (lifted with the camera calibration)",
    "closing": "map: layer 1 dir2 at the peak (+ second view or depth normal for the 3D line)",
    "approach": "map: depth surface normal at the peak, made perpendicular to the closing line",
    "confidence": "map: score at the peak x direction coherence x conf layer",
}


def record_from_candidates(cands: list[Candidate], templates: dict, meta: dict | None = None) -> list[Record]:
    """One record (base frame, source "estimate") per instance id: its candidates, the template's motion if the kind has
    one, provenance of every field and the decode log. Candidates of a kind without a template get width 0."""
    records = []
    for inst in sorted({c.inst for c in cands}):
        mine = [c for c in cands if c.inst == inst]
        kind = mine[0].kind
        tpl = templates.get(kind, {})
        grasps = [
            Grasp(
                f"c{k}",
                kind,
                c.point.tolist(),
                c.approach.tolist(),
                c.closing.tolist(),
                tpl.get("width", 0.0),
                tpl.get("hold_width", 0.0),
            )
            for k, c in enumerate(mine)
        ]
        motion = None
        prov = {k: v for k, v in MAP_FIELDS.items()}
        prov |= {"width": f"template:{kind}", "hold_width": f"template:{kind}"}
        m = tpl.get("motion")
        if m is not None:
            best = mine[0]
            axis = axis_from_rule(m["axis_rule"], best.approach, best.closing)
            motion = Motion(
                m["joint_type"], "", axis.tolist(), best.point.tolist(), 1.0, 0.0, m["travel"], m["q_range"]
            )
            prov |= {
                "motion.joint_type": f"template:{kind}",
                "motion.axis": f"template:{kind} rule '{m['axis_rule']}' (a, l = decoded approach, closing line)",
                "motion.point": "not in the map: set to the contact point p (the hinge position is not recoverable)",
                "motion.travel": f"template:{kind}",
                "motion.q_range": f"template:{kind}",
            }
        rec = Record(
            Part(f"decoded_{inst}", kind, "base", "estimate", float(max(c.confidence for c in mine)), ""),
            grasps,
            motion,
            selected=grasps[0].id,
            meta=dict(meta or {}),
            frame="base",
            provenance=prov,
            decode_log=[candidate_log(c) for c in mine],
        )
        records.append(rec)
    return records
