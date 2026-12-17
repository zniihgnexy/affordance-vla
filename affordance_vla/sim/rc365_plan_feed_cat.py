"""The category-level plan during a closed-loop episode of S4-0's scenes (AFFO-66, S5-1; simulator, CPU).

`CategoryOracle` is `PlanOracle` with the event of the plan taken from the category-level label of the instance the policy
meets (S4-1: `rc365_category`, the test-time truth of I-GT and K-GT): the label is read once at the episode start, in the
instance's body frame (`CategoryModel.target`, no demonstration read), and carried with the instance's pose, in the observation's base frame (the policy's, `PlanOracle._frame`), at every query (as
`rc365_category.per_step_labels` does for the training labels), so the plan keeps pointing at the handle when the object or the
drawer moves. The event fields are those of the K-GT plan tables (`rc365_category.event_arrays`): contact = the label's
`centre`, approach = its `path`, closing = its line (`rc365_plan.canonical_line`), motion = its direction (drawer), turn = 0,
kind grasp / slide. The oracle's event detector (both fingers held for 5 steps, or 3 steps of finger contact with the target
part) and its measurements of the first event are unchanged; it adds the distance from the first event to the label's contact
`point` on the handle surface (`first_event_to_point_m`) and the true contact in the world at the start (`start`).

`CategoryPlanFeed` gives the policy that plan (mode "F"), or none at all with mode "none" (C0: the oracle only measures).
`CategoryPredictedFeed` is `PredictedPlanFeed` (the plan from a learned map's record, AFFO-60) with this oracle for the truth
and the plan end, and the prediction files keyed by `<cell>_<seed>.json`. AFFO-20 / AFFO-60 behaviour is unchanged: both feeds
only override the `_make_oracle` / `_pred_name` hooks, whose defaults are what they did before.
"""
from __future__ import annotations

import numpy as np

from affordance_vla.affordance import category as cat
from affordance_vla.analysis import direction_edit as de
from affordance_vla.plan.rc365_plan import PlanEvent, canonical_line, quat_to_mat
from affordance_vla.sim import rc365_category_data as data
from affordance_vla.sim.rc365_afford_labels import _body_pose
from affordance_vla.sim.rc365_plan_feed import PlanFeed
from affordance_vla.sim.rc365_plan_feed_pred import PredictedPlanFeed
from affordance_vla.sim.rc365_plan_oracle import PlanOracle

TASK_KIND = {"CoffeeSetupMug": "mug_handle", "OpenDrawer": "drawer_handle"}


class CategoryOracle(PlanOracle):
    def __init__(self, models: dict[str, cat.CategoryModel], task: str, record_pose: bool = False):
        if task not in TASK_KIND:
            raise ValueError(f"category labels exist for {sorted(TASK_KIND)}, not {task}")
        # `stats` only says what kind of target the oracle looks for; the event comes from the label (`_event`)
        stats = {task: {"kind": "part" if task == "OpenDrawer" else "object", "categories": {"mug": {}}}}
        super().__init__(stats, task, "true", 0.10, record_pose)
        self.cat_model = models[TASK_KIND[task]]
        self._labels: dict[int, cat.CategoryTarget] = {}
        self.point_now = self.start = self.first_point_gap = None

    def reset(self, env, seed: int, obs: dict) -> None:
        self._labels, self.first_point_gap = {}, None
        super().reset(env, seed, obs)
        base_pos, base_rot = self._frame(obs)
        placed = self._placed(obs)
        self.start = {"centre_world": (base_pos + base_rot @ placed["centre"]).tolist(),
                      "point_world": (base_pos + base_rot @ placed["point"]).tolist()}

    def _label(self) -> cat.CategoryTarget:
        """The instance's label in its body frame, read once per body at the first call (the episode start)."""
        body = self.body
        if body not in self._labels:
            geom = data.part_geometry(self.env, body) if self.is_part else data.object_geometry(self.env, "obj")
            self._labels[body] = self.cat_model.target(geom)
        return self._labels[body]

    def _placed(self, obs: dict) -> dict:
        rot, pos = _body_pose(self.env, self.body)
        base_pos, base_rot = self._frame(obs)  # the observation's base frame, the policy's (not the base body's)
        return self._label().in_base(cat.InstanceGeometry("", None, rot, pos, base_rot, base_pos))

    def _event(self, obs: dict) -> PlanEvent:
        placed = self._placed(obs)
        base_pos, base_rot = self._frame(obs)
        self.point_now = placed["point"]
        self._world, self._rotation = base_pos + base_rot @ placed["centre"], base_rot
        return PlanEvent("slide" if self.is_part else "grasp", placed["centre"], placed["path"],
                         canonical_line(placed["closing"]), placed["motion"], np.zeros(3))

    def after_step(self, obs: dict, closing: bool) -> None:
        had = self.reach is not None
        super().after_step(obs, closing)
        if self.reach is not None and not had:  # the first event: how far from the contact point on the handle
            self.first_point_gap = float(np.linalg.norm(self._rel(obs) - self.point_now))

    def result(self) -> dict:
        return {**super().result(), "label_source": "category", "start": self.start,
                "first_event_to_point_m": self.first_point_gap}


class _CategoryFeed:
    """Mixin: `models` (kind -> CategoryModel) must be set before `PlanFeed.__init__` runs."""

    models: dict[str, cat.CategoryModel]

    def _make_oracle(self, stats, task, given, shift_m, record_pose):
        return CategoryOracle(self.models, task, record_pose)


class CategoryPlanFeed(_CategoryFeed, PlanFeed):
    """`edit` (AFFO-83, S6-2; default None = the plan as before): "wrong" / "none", see `analysis/direction_edit.py`. Only the
    vector sent to the policy changes; the oracle's measurements (the first event, `first_event_pose`) still use the true label."""

    def __init__(self, models: dict[str, cat.CategoryModel], task: str, mode: str, record_pose: bool = True,
                 edit: str | None = None):
        if edit is not None and edit not in de.EDITS:
            raise ValueError(f"edit must be None or one of {de.EDITS}, got {edit!r}")
        self.models, self.edit = models, edit
        super().__init__({}, task, mode, "true", 0.0, record_pose)

    def _given(self, plan: np.ndarray, obs: dict) -> np.ndarray:
        if self.edit is None:
            return plan
        return de.edit_plan(plan, self.edit, quat_to_mat(obs["state.base_rotation"]))


class CategoryPredictedFeed(_CategoryFeed, PredictedPlanFeed):
    def __init__(self, models: dict[str, cat.CategoryModel], task: str, mode: str, preds, cell: str,
                 record_pose: bool = True):
        self.models, self.cell = models, cell
        super().__init__({}, task, mode, "true", 0.0, preds)
        self.oracle.record_pose = self.record_pose = record_pose

    def _pred_name(self, seed: int) -> str:
        return f"{self.cell}_{seed}.json"
