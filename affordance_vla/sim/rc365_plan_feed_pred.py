"""The plan from a learned map instead of the oracle (AFFO-60, S3-2; simulator side, CPU).

`PredictedPlanFeed` is `PlanFeed` with the plan made from the record of `scripts/affordance/s3_2_predict_plans.py`
(`<preds>/<task>_<seed>.json`, the map read at the start of this very episode). What comes from the map: the contact,
the
approach direction and the closing line (`rc365_map_plan.plan_from_map`, every frame change explicit). What comes
from the
simulator because a map does not hold it (listed in the episode record under `plan.gt_fields`): `kind`, `motion`,
`turn`,
and the moment the plan ends (the oracle's event detector: both fingers held the object for 5 steps, or 3 steps of
finger
contact with the target part, as in training). The oracle also keeps measuring the true contact, so every episode
records how far the first event was from the true and from the predicted contact.

At reset the feed checks that the views it renders are the ones the map was read from (pixel hash) and that the base
body is where it was: `plan.frame_match` in the record. A map that found nothing gives no plan (zeros) all episode.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from affordance_vla.affordance.record import Record
from affordance_vla.plan.rc365_map_plan import (
    GT_FIELDS,
    MAP_FIELDS,
    Framed,
    MapPlan,
    map_plan_from_record,
    plan_from_map,
    q7_pose,
    s2_1_pose,
)
from affordance_vla.plan.rc365_plan import no_plan
from affordance_vla.sim.rc365_afford_labels import base_pose
from affordance_vla.sim.rc365_map_frames import pixel_hash, render_views
from affordance_vla.sim.rc365_plan_feed import PlanFeed
from affordance_vla.sim.rc365_plan_oracle import inner_env

PRED_RADII_M = (0.03, 0.05)


class PredictedPlanFeed(PlanFeed):
    def __init__(self, stats: dict, task: str, mode: str, given: str, shift_m: float, preds: Path):
        if given != "true":
            raise ValueError("a predicted plan is not shifted: given must be 'true'")
        super().__init__(stats, task, mode, given, shift_m)
        self.preds, self.pred = Path(preds), None
        self.map_plan: MapPlan | None = None
        self.first_event: dict | None = None

    def reset(self, env, seed: int, obs: dict) -> None:
        super().reset(env, seed, obs)
        self.pred = json.loads((self.preds / self._pred_name(seed)).read_text())
        self.pose_s21 = s2_1_pose(np.asarray(self.pred["s21_R"]), np.asarray(self.pred["s21_t"]))
        record = None if self.pred["record"] is None else Record.from_dict(self.pred["record"])
        self.map_plan = None if record is None else map_plan_from_record(record, self.pose_s21)
        self.first_event = None
        rotation, position = base_pose(inner_env(env))
        self.frame_match = {
            "base_body": bool(
                np.allclose(rotation, self.pose_s21.R, atol=1e-6) and np.allclose(position, self.pose_s21.t, atol=1e-6)
            ),
            "pixels": self._pixels_match(env),
        }

    def _pred_name(self, seed: int) -> str:
        return f"{self.oracle.task}_{seed}.json"

    def _pixels_match(self, env) -> bool:
        return pixel_hash(render_views(inner_env(env))["rgb"]) == self.pred["frame_sha"]

    def example(self, obs: dict, step: int) -> dict:
        from affordance_vla.sim.rc365_policy_io import build_example

        true_plan = self.oracle.plan(obs)  # keeps the oracle's target and contact up to date
        truth = self.oracle._event(obs)
        rel = np.asarray(obs["state.end_effector_position_relative"], dtype=float)
        plan = no_plan() if self.oracle.event_step is not None else plan_from_map(self.map_plan, obs, truth, rel)
        pose = q7_pose(obs)
        pred_world = None if self.map_plan is None else self.map_plan.contact
        self.queries.append(
            {
                "step": step,
                "plan": plan.tolist(),
                "plan_true": true_plan.tolist(),
                "contact": None if pred_world is None else pose.from_world(Framed("world", pred_world)).xyz.tolist(),
                "contact_world": None if pred_world is None else pred_world.tolist(),
                "contact_true_world": np.asarray(self.oracle.contact_world_now).tolist(),
            }
        )
        return build_example(obs, plan=plan, plan_mode=self.mode, cameras=self.cameras)

    def after_step(self, obs: dict, action: dict) -> None:
        had = self.oracle.reach is not None
        super().after_step(obs, action)
        if self.oracle.reach is not None and not had:  # the first event of this step: where the gripper was
            self.first_event = {
                "gripper_rel": np.asarray(obs["state.end_effector_position_relative"], float),
                "pose": q7_pose(obs),
            }

    def result(self) -> dict:
        out = self.oracle.result()
        pred = self.pred
        out |= {
            "source": "predicted",
            "gt_fields": list(GT_FIELDS),
            "map_fields": list(MAP_FIELDS),
            "frame_match": self.frame_match,
            "head": pred["head"],
            "record": pred["record"],
            "n_candidates": pred["n_candidates"],
            "chosen": pred["chosen"],
            "plan_first": self.queries[0]["plan"] if self.queries else None,
            "gt_contact_world": pred["gt"]["contact_world"],
            "pred_contact_world": None,
            "pred_to_true_m": pred.get("chosen_to_gt_m"),
        }
        if self.map_plan is not None:
            out["pred_contact_world"] = self.map_plan.contact.tolist()
        if self.first_event is not None and self.map_plan is not None:
            fe = self.first_event
            at = fe["pose"].from_world(Framed("world", self.map_plan.contact)).xyz
            d = float(np.linalg.norm(fe["gripper_rel"] - at))
            out |= {
                "first_event_to_pred_m": d,
                **{f"reached_pred_{int(r * 100)}cm": bool(d <= r) for r in PRED_RADII_M},
            }
        if out.get("distance_to_true") is not None:  # the oracle's `reached_true` is the 3 cm one
            out["reached_true_5cm"] = bool(out["distance_to_true"] <= 0.05)
        return out
