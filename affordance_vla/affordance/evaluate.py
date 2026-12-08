"""Round trip and per-sample evaluation: true maps -> decode -> record, compared with the true record, field by field.

`VARIANTS` are the settings of the S1-1 table: pixel or 16-px patch resolution, the 2D layers only or with the optional
3D layers, one view or two. `evaluate_sample` returns one flat row of numbers (None where the field does not exist);
`affordance_vla/affordance/tables.py` turns rows into the report tables.
"""

from __future__ import annotations

import numpy as np

from affordance_vla.affordance import metrics as met
from affordance_vla.affordance.decode import Candidate, DecodeConfig, decode_maps
from affordance_vla.affordance.labels import patchify
from affordance_vla.affordance.lift import to_point_map, view_agreement
from affordance_vla.affordance.record import Record
from affordance_vla.affordance.schema import ViewMap
from affordance_vla.affordance.templates import record_from_candidates

VARIANTS = {
    "pixel": {"patch": 1, "use_3d": False, "views": "all", "offset": False},
    "pixel_1view": {"patch": 1, "use_3d": False, "views": "best", "offset": False},
    "pixel_3d": {"patch": 1, "use_3d": True, "views": "all", "offset": False},
    "patch16": {"patch": 16, "use_3d": False, "views": "all", "offset": False},
    "patch16_offset": {"patch": 16, "use_3d": False, "views": "all", "offset": True},
    "patch16_offset_3d": {"patch": 16, "use_3d": True, "views": "all", "offset": True},
}
# the same settings reading the contact-depth layer `cdepth` (the contact's own depth along the view ray)
VARIANTS_CD = {f"{k}_cd": v | {"use_cd": True} for k, v in VARIANTS.items()}
ALL_VARIANTS = VARIANTS | VARIANTS_CD
HIT_M = 0.02  # a candidate counts as right for calibration if its contact is within this of the truth


def variant_views(pixel_views: list[ViewMap], variant: dict) -> list[ViewMap]:
    views = pixel_views
    if variant["views"] == "best":
        views = [max(pixel_views, key=lambda v: int((v.inst == 1).sum()))]
    if variant["patch"] > 1:
        views = [patchify(v, variant["patch"], variant["offset"]) for v in views]
    return views


def decode_variant(pixel_views: list[ViewMap], variant: dict, templates: dict, meta: dict | None = None):
    """(candidates, records) decoded from the views of one variant."""
    views = variant_views(pixel_views, variant)
    kw = {"use_3d_layers": variant["use_3d"], "use_contact_depth": variant.get("use_cd", False)}
    if "max_candidates" in variant:
        kw["max_candidates"] = variant["max_candidates"]
    cands = decode_maps(views, DecodeConfig.for_patch(variant["patch"], **kw))
    return cands, record_from_candidates(cands, templates, meta)


def _axis(m) -> np.ndarray:
    return np.asarray(m.axis) * m.open_sign


def evaluate_sample(pixel_views: list[ViewMap], truth: Record, templates: dict, variant: dict) -> dict:
    """One row: the errors of the best-matching decoded candidate against the truth's grasp (the nearest candidate of
    the target kind is the match; `top_*` fields use the highest-confidence candidate, what a system would use)."""
    g = truth.grasps[0]
    p_true, l_true, a_true = np.asarray(g.point), np.asarray(g.closing), np.asarray(g.approach)
    cands, records = decode_variant(pixel_views, variant, templates)
    row: dict = {"n_candidates": len(cands), "kind": truth.part.role}
    if not cands:
        return row | {"decoded": False}
    top = cands[0]
    near = min(cands, key=lambda c: met.contact_error_m(c.point, p_true))
    row |= {"decoded": True, "top_conf": top.confidence, "top_is_target": met.target_selected(top.inst, 1)}
    for name, c in (("top", top), ("near", near)):
        err = met.contact_error_m(c.point, p_true)
        row[f"{name}_contact_m"] = err
        row[f"{name}_closing_deg"] = met.closing_error_deg(c.closing, l_true)
        row[f"{name}_approach_deg"] = met.approach_error_deg(c.approach, a_true)
    row["top_pixel_px"] = met.pixel_error(pixel_views[0].camera, top.point, p_true)
    row["recall"] = met.multi_candidate_recall([c.point for c in cands], p_true[None], l_true[None], tol_m=HIT_M)
    row["top_hit"] = int(row["top_contact_m"] <= HIT_M)
    row |= _template_fields(truth, records, cands, top)
    if len(pixel_views) > 1:
        masks = [v.inst == 1 for v in pixel_views]
        agree = view_agreement(to_point_map(pixel_views), masks)
        row["view_agree_median_m"], row["view_agree_overlap"] = agree["median_m"], agree["overlap"]
    return row


def _template_fields(truth: Record, records: list[Record], cands: list[Candidate], top: Candidate) -> dict:
    """The fields that do not come from the map (template), against the truth; the signed axis and travel for parts."""
    g, out = truth.grasps[0], {}
    rec = next((r for r in records if r.part.role == top.kind), None)
    if rec is None:
        return out
    out["width_err_m"] = abs(rec.grasps[0].width - g.width)
    out["hold_width_err_m"] = abs(rec.grasps[0].hold_width - g.hold_width)
    if truth.motion is not None and rec.motion is not None:
        u_true, u_pred = _axis(truth.motion), _axis(rec.motion)
        out["axis_signed_deg"] = met.axis_signed_error_deg(u_pred, u_true)
        out["axis_unsigned_deg"] = min(out["axis_signed_deg"], 180 - out["axis_signed_deg"])
        out["axis_offset_m"] = met.axis_offset_m(rec.motion.point, u_true, truth.motion.point)
        out["travel_err"] = abs(abs(rec.motion.q_target - rec.motion.q) - abs(truth.motion.q_target - truth.motion.q))
        out["joint_type_ok"] = int(rec.motion.joint_type == truth.motion.joint_type)
    return out
