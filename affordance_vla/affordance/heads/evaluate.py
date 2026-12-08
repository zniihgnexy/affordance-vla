"""Score the candidates a head's maps decode to against the true targets of a frame (numpy only).

One call = one frame, one head. The decoder returns every candidate; the frame's true targets are the demonstrated one
(`source` "demo", the one the instruction names) and the template instances. Rules that keep the numbers honest:

- candidates whose peak lies in a cell without a label (`IGNORE`, or a left-out template faucet) are dropped: those
cells
  are neither positive nor negative (the same rule as in the loss); a template faucet is not scored either;
- a candidate is matched to a target one-to-one, closest first, within `ASSOC_M`; a target is *found* within `FOUND_M`;
- the instruction's choice is the candidate with the largest selection score; it is right if the true target nearest
to it
  (within `ASSOC_M`) is the demonstrated one. Chance is 1 / (number of scored targets);
- direction and approach are real labels for the demonstrated target only (a template's are placeholders): the rows
carry
  `source` so tables can keep them apart.
"""

from __future__ import annotations

import numpy as np

from affordance_vla.affordance import metrics as met
from affordance_vla.affordance.decode import Candidate
from affordance_vla.affordance.heads.targets import MIN_CONTACT_Z
from affordance_vla.affordance.lift import project
from affordance_vla.affordance.schema import Camera

ASSOC_M = 0.10
FOUND_M = 0.03
LEFT_OUT = ("template", "faucet_handle")  # (source, kind) of the targets that are not scored


def scored_targets(targets: list[dict], cameras: list[Camera] | None = None) -> list[dict]:
    """The targets that are scored: not a template faucet, and (given the cameras) not one whose contact is nearer than
    `MIN_CONTACT_Z` to a camera (no label there, see `targets.py`)."""
    keep = [t for t in targets if (t["source"], t["kind"]) != LEFT_OUT]
    if cameras is None:
        return keep
    return [t for t in keep if all(project(c, t["record"].grasps[0].point)[1][0] >= MIN_CONTACT_Z for c in cameras)]


def _peak_valid(c: Candidate, valid: np.ndarray, valid_patch: int, cand_patch: int) -> bool:
    """Is any of the candidate's peaks on a labelled cell? `valid` (V, h, w) at `valid_patch` pixels per cell."""
    for q in c.peaks:
        r, k = q.cell
        v_r = min(int((r + 0.5) * cand_patch // valid_patch), valid.shape[1] - 1)
        v_c = min(int((k + 0.5) * cand_patch // valid_patch), valid.shape[2] - 1)
        if valid[q.view, v_r, v_c]:
            return True
    return False


def evaluate_frame(
    cands: list[Candidate],
    selection: np.ndarray,
    targets: list[dict],
    cameras: list[Camera],
    valid: np.ndarray,
    valid_patch: int,
    cand_patch: int,
) -> tuple[dict, list[dict], list[dict]]:
    """(frame row, one row per scored target, one row per kept candidate). `selection` has one score per candidate."""
    keep = [k for k, c in enumerate(cands) if _peak_valid(c, valid, valid_patch, cand_patch)]
    cands, selection = [cands[k] for k in keep], np.asarray(selection, float)[keep]
    ts = scored_targets(targets, cameras)
    true_p = np.array([t["record"].grasps[0].point for t in ts], float).reshape(-1, 3)
    pred_p = np.array([c.point for c in cands], float).reshape(-1, 3)
    pairs = {j: i for i, j in met.match(pred_p, true_p, ASSOC_M)}  # target -> candidate
    rows = []
    for j, t in enumerate(ts):
        g = t["record"].grasps[0]
        row = {
            "kind": t["kind"],
            "source": t["source"],
            "named": int(t["named"]),
            "views_on_target": int(sum(t["contact_on_target"])),
            "decoded": j in pairs,
        }
        if j in pairs:
            c = cands[pairs[j]]
            err = met.contact_error_m(c.point, g.point)
            two = [q.p for q in c.peaks]
            row |= {
                "conf": c.confidence,
                "contact_m": err,
                "closing_deg": met.closing_error_deg(c.closing, g.closing),
                "approach_deg": met.approach_error_deg(c.approach, g.approach),
                "pixel_px": float(np.nanmean([met.pixel_error(cam, c.point, g.point) for cam in cameras])),
                "depth_along_ray_m": float(
                    np.linalg.norm(c.point - cameras[0].centre)
                    - np.linalg.norm(np.asarray(g.point) - cameras[0].centre)
                ),
                "view_gap_m": float(np.linalg.norm(two[0] - two[1])) if len(two) == 2 else None,
                "found": int(err <= FOUND_M),
            }
        rows.append(row)
    matched = {pairs[j]: rows[j] for j in pairs}
    cand_rows = [
        {"conf": c.confidence, "sel": float(selection[k]), "correct": int(k in matched and matched[k]["found"] == 1)}
        for k, c in enumerate(cands)
    ]
    named = next((j for j, t in enumerate(ts) if t["named"]), None)
    top = int(np.argmax(selection)) if len(cands) else None
    near = None
    if top is not None and len(ts):
        d = np.linalg.norm(true_p - pred_p[top], axis=1)
        near = int(np.argmin(d)) if d.min() <= ASSOC_M else None
    frame = {
        "n_targets": len(ts),
        "n_candidates": len(cands),
        "recall": sum(r.get("found", 0) for r in rows) / len(ts) if ts else float("nan"),
        "precision": sum(c["correct"] for c in cand_rows) / len(cands) if cands else float("nan"),
        "named_found": int(named is not None and rows[named].get("found", 0) == 1),
        "named_top": int(near is not None and near == named),
        "named_top_hit": int(
            top is not None and named is not None and met.contact_error_m(pred_p[top], true_p[named]) <= FOUND_M
        ),
        "chance_top": 1 / len(ts) if ts else float("nan"),
    }
    return frame, rows, cand_rows
