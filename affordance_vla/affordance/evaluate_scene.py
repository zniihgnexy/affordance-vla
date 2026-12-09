"""Round trip of a frame with many labelled instances: true maps -> decode -> candidates, matched to every true target.

A frame (one pair of views) holds the demonstrated target (`source` "demo": read from the demonstration) and every other
instance of the labelled kinds that is in view (`source` "template": placed by the kind's template). The decoder does
not know which one the instruction names, so it returns every candidate. `evaluate_scene` gives one row per true target
(the error of the candidate matched to it; no candidate = a miss) and one row for the frame (how many targets, how many
candidates, recall, precision, whether the named target was found and ranked first).
"""

from __future__ import annotations

import numpy as np

from affordance_vla.affordance import metrics as met
from affordance_vla.affordance.evaluate import HIT_M, _axis, decode_variant
from affordance_vla.affordance.record import Record
from affordance_vla.affordance.schema import ViewMap

ASSOC_M = 0.10  # a candidate can be the decode of a target of the same kind only within this distance
FOUND_M = 0.03  # a target counts as found (recall, precision) if its matched candidate is within this
MAX_CANDIDATES = 40  # per view: a frame can hold dozens of targets


def match_targets(cands, targets: list[dict]) -> dict[int, int]:
    """target index -> candidate index: one-to-one within `ASSOC_M`, per kind, closest pairs first."""
    pairs: dict[int, int] = {}
    for kind in {t["kind"] for t in targets}:
        ti = [i for i, t in enumerate(targets) if t["kind"] == kind]
        ci = [j for j, c in enumerate(cands) if c.kind == kind]
        if not ti or not ci:
            continue
        true_p = np.array([targets[i]["record"].grasps[0].point for i in ti], float)
        pred_p = np.array([cands[j].point for j in ci], float)
        for a, b in met.match(pred_p, true_p, ASSOC_M):
            pairs[ti[b]] = ci[a]
    return pairs


def _target_row(t: dict, cand, rec_est: Record | None, views: list[ViewMap]) -> dict:
    truth: Record = t["record"]
    g = truth.grasps[0]
    p_true, l_true, a_true = np.asarray(g.point), np.asarray(g.closing), np.asarray(g.approach)
    row = {
        "kind": t["kind"],
        "source": t["source"],
        "named": int(t["named"]),
        "inst": t["inst"],
        "views_on_target": int(sum(t["contact_on_target"])),
        "decoded": cand is not None,
    }
    if cand is None:
        return row
    err = met.contact_error_m(cand.point, p_true)
    row |= {
        "top_conf": cand.confidence,
        "top_contact_m": err,
        "top_closing_deg": met.closing_error_deg(cand.closing, l_true),
        "top_approach_deg": met.approach_error_deg(cand.approach, a_true),
        "top_pixel_px": met.pixel_error(views[0].camera, cand.point, p_true),
        "top_hit": int(err <= HIT_M),
        "depth_along_ray_m": float(
            np.linalg.norm(cand.point - views[0].camera.centre) - np.linalg.norm(p_true - views[0].camera.centre)
        ),
    }
    if truth.motion is not None and rec_est is not None and rec_est.motion is not None:
        u_true, u_pred = _axis(truth.motion), _axis(rec_est.motion)
        row["axis_signed_deg"] = met.axis_signed_error_deg(u_pred, u_true)
        row["axis_unsigned_deg"] = min(row["axis_signed_deg"], 180 - row["axis_signed_deg"])
        row["axis_offset_m"] = met.axis_offset_m(rec_est.motion.point, u_true, truth.motion.point)
        row["joint_type_ok"] = int(rec_est.motion.joint_type == truth.motion.joint_type)
        row["width_err_m"] = abs(rec_est.grasps[0].width - g.width)
    return row


def evaluate_scene(
    pixel_views: list[ViewMap], targets: list[dict], templates: dict, variant: dict
) -> tuple[dict, list[dict]]:
    """(frame row, target rows) for one decode of the frame's pixel-resolution views with one variant.

    `targets`: dicts with `record` (the true Record, one grasp, base frame), `kind`, `source`, `named`, `inst`,
    `contact_on_target` (per view: does the true contact project inside the target's silhouette)."""
    cands, records = decode_variant(pixel_views, variant | {"max_candidates": MAX_CANDIDATES}, templates)
    pairs = match_targets(cands, targets)
    by_inst = {r.part.id: r for r in records}
    rows = []
    for i, t in enumerate(targets):
        j = pairs.get(i)
        cand = None if j is None else cands[j]
        est = None if cand is None else by_inst.get(f"decoded_{cand.inst}")
        rows.append(_target_row(t, cand, est, pixel_views))
    found = [i for i, j in pairs.items() if rows[i]["top_contact_m"] <= FOUND_M]
    named = next((i for i, t in enumerate(targets) if t["named"]), None)
    findable = [i for i, t in enumerate(targets) if sum(t["contact_on_target"]) >= 1]
    order = sorted(range(len(cands)), key=lambda j: -cands[j].confidence)
    named_j = pairs.get(named) if named is not None and named in found else None
    frame = {
        "n_targets": len(targets),
        "n_template": sum(t["source"] == "template" for t in targets),
        "n_candidates": len(cands),
        "n_findable": len(findable),
        "recall": len(found) / len(targets) if targets else float("nan"),
        "recall_findable": len([i for i in found if i in findable]) / len(findable) if findable else float("nan"),
        "precision": len(found) / len(cands) if cands else float("nan"),
        "named_found": int(named_j is not None),
        "named_top": int(named_j is not None and order[0] == named_j),
        "named_rank": None if named_j is None else order.index(named_j) + 1,
        "chance_top": 1 / len(targets) if targets else float("nan"),
    }
    return frame, rows
