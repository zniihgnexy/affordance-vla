"""K-Pred-Reg: route B's record as the plan file the closed loop reads (AFFO-73, S5-4; numpy / scipy, CPU, no simulator).

The closed loop of K-Pred reads, at every episode start, `<preds>/<cell>_<seed>.json` (`CategoryPredictedFeed`): the record the map
gave on the very frame the policy sees, the base pose that frame was rendered in, and the truth for scoring only. S5-1 wrote those
files with the 2D head (`scripts/affordance/s5_1_predict_plans.py`, record source `head_2d`). Here the record comes from route B of
S5-2 (`pred:category_reg`, tier B-geo): the registration of the category map on the two depth maps, `category_register_pred.predict`,
unchanged and with the parameters registered in `configs/affordance/s5_register.yaml`.

What the prediction reads is `load_inputs`: the two cameras' depth, intrinsics and poses (nothing else of the frame file; no
segmentation, no instance name, no truth). The truth fields of the plan file (`gt`, `chosen_to_gt_m`) come from `load_truth` and are
only written next to the record, for scoring and drawing.

The one thing this module adds to route B's record is `meta["frame_tag"]`: the plan code (`rc365_map_plan.map_plan_from_record`) needs
the record's frame stamped, as the 2D head's records are; route B's records are in the same frame (the robot base body's pose when the
views were rendered, `S2_1_FRAME`; S5-2's benchmark scores them against the truth in that frame).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from affordance_vla.affordance import category as cat
from affordance_vla.affordance import category_register as cr
from affordance_vla.affordance import category_register_pred as crp
from affordance_vla.affordance.category_map import carry, window_by_robot
from affordance_vla.affordance.record import Record
from affordance_vla.plan.rc365_map_plan import Framed, map_plan_from_record, s2_1_pose
from affordance_vla.sim.object_surface import Surface
from affordance_vla.viz.framed import S2_1_FRAME

SOURCE = crp.SOURCE  # "pred:category_reg"
RECORD_SOURCES = ("head_2d", "category_reg")  # the switch of scripts/affordance/s5_4_predict_plans.py; head_2d is S5-1's
INPUT_KEYS = ("rgb", "depth", "K", "T", "s21_R", "s21_t", "lang", "frame_sha", "task", "seed", "index")
TRUTH_KEYS = ("gt_contact_world", "gt_contact_q7", "gt_kind")


def load_inputs(path: Path | str) -> dict:
    """The inputs of a prediction from an S5-1 frame file (`s5_1_render_frames.py`): nothing else is read."""
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in INPUT_KEYS}
    for k in ("lang", "frame_sha", "task"):
        out[k] = str(out[k])
    out["index"], out["seed"] = int(out["index"]), int(out["seed"])
    return out


def load_truth(path: Path | str) -> dict:
    """The truth of a frame file, for the plan file's `gt` block (scoring and drawing only)."""
    with np.load(path, allow_pickle=False) as z:
        return {"contact_world": z["gt_contact_world"].tolist(), "contact_q7": z["gt_contact_q7"].tolist(), "kind": str(z["gt_kind"])}


def register(model: cat.CategoryModel, inputs: dict, cfg: dict) -> dict:
    """Route B (B-geo) on one frame's inputs: `{"record", "status", "info"}` (the layout of `s5_bench.py`), the record stamped
    with `meta["frame_tag"]`."""
    rc = cr.RegisterConfig.from_dict(cfg["register"])
    cc = crp.ChoiceConfig.from_dict(cfg.get("choice", {}))
    cal = crp.FrameCalibration.from_dict(cfg.get("frame", {}))
    rd = crp.ReadConfig.from_dict(cfg.get("read", {}))
    points = cr.lift_views(inputs, rc)
    meta = {"frame": f"{inputs['task']}_{inputs['seed']}", "frame_tag": S2_1_FRAME}
    return crp.predict(model, points, rc, cc, cal, meta, rd)


def plan_file(model: cat.CategoryModel, inputs: dict, truth: dict, cfg: dict, head_info: dict) -> dict:
    """The file `CategoryPredictedFeed` reads for this episode (layout of `s3_2_predict_plans.plan_file`)."""
    res = register(model, inputs, cfg)
    pose = s2_1_pose(inputs["s21_R"], inputs["s21_t"])
    record = None if res["record"] is None else Record.from_dict(res["record"])
    gt = np.asarray(truth["contact_world"], float)
    candidates = []
    if record is not None:
        point = np.asarray(record.grasp(record.selected).point, float)
        candidates = [{"point_s21": point.tolist(), "confidence": float(res["info"]["inlier_share"]), "selection": None,
                       "point_world": pose.to_world(Framed(pose.frame, point)).xyz.tolist()}]
    body = {"task": inputs["task"], "seed": inputs["seed"], "index": inputs["index"], "lang": inputs["lang"],
            "frame_sha": inputs["frame_sha"], "head": head_info, "n_candidates": len(candidates),
            "s21_R": inputs["s21_R"].tolist(), "s21_t": inputs["s21_t"].tolist(), "gt": truth,
            "candidates": candidates, "chosen": 0 if record is not None else None,
            "record": res["record"], "status": res["status"], "register_info": res["info"]}
    if record is not None:
        mp = map_plan_from_record(record, pose)
        body["map_plan_world"] = {k: getattr(mp, k).tolist() for k in ("contact", "approach", "closing")}
        body["chosen_to_gt_m"] = float(np.linalg.norm(mp.contact - gt))
        body["nearest_candidate_to_gt_m"] = body["chosen_to_gt_m"]
    return body


def register_map(model: cat.CategoryModel, inputs: dict, cfg: dict) -> dict | None:
    """Route B's map for drawing (review pack panel B): the registered cluster's observed points (base frame), the category map's
    score carried onto them (the competing region is `handle`: `ReadConfig`), the fitted body and the category frame. The same steps
    as `register` (`category_register_pred.candidates` -> `register_frame` -> `carry`); None when no cluster registered a handle."""
    rc = cr.RegisterConfig.from_dict(cfg["register"])
    cc = crp.ChoiceConfig.from_dict(cfg.get("choice", {}))
    cal = crp.FrameCalibration.from_dict(cfg.get("frame", {}))
    rd = crp.ReadConfig.from_dict(cfg.get("read", {}))
    cands, z_table = crp.candidates(cr.lift_views(inputs, rc), rc, cc)
    if not cands or cands[0].handle is None:
        return None
    cand = cands[0]
    frame = crp.register_frame(cand.fit, cand.handle[0], cal)
    if model._tree is None:
        model._tree = cKDTree(model.field.points)
    carried = window_by_robot(carry(model.field, frame, Surface(cand.points, np.zeros_like(cand.points)), tree=model._tree),
                              frame, np.zeros(3), True)
    in_cat = frame.point_to_category(cand.points)
    handle = (in_cat[:, 0] > rd.handle_x_min) & (np.abs(in_cat[:, 1]) < rd.handle_y_abs)
    return {"points": cand.points, "score": np.asarray(replace(carried, score=np.where(handle, carried.score, 0.0)).score, float),
            "handle": handle, "centre_xy": cand.fit.centre, "radius": np.float64(cand.fit.radius), "z_table": np.float64(z_table),
            "azimuth": np.float64(cand.handle[0]), "inlier_share": np.float64(cand.fit.inlier_share)}
