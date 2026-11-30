"""LIBERO: the scripted grasp as a closed-loop test of the plan's contact point, without a window.

The controller (affordance_vla/sim/scripted_grasp.py) goes to the grasp and release points that the ORACLE plan uses
(offsets measured on the demonstrations) and reads only simulator state. `shift_m` moves the grasp point sideways by
that distance in direction `shift_deg` (degrees from +x in the table plane), so the success rate over shifts says how
precisely the plan's contact has to be for the action to succeed.

Needs the LIBERO simulator env; LIBERO and robosuite are imported inside the functions.
"""
from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from affordance_vla.sim.closed_loop import Episode, HeadlessCamera, run_closed_loop
from affordance_vla.sim.scripted_grasp import GraspSettings, GraspState, Targets, next_action

REPO = Path(__file__).resolve().parents[2]
SETTLE_STEPS = 30
MAX_STEPS = 600
IDLE = [0.0] * 6 + [-1.0]


def prepare_libero(config: dict) -> None:
    """LIBERO reads its paths at import: point it at the local checkout before anything imports it."""
    checkout, settings = REPO / config["libero_pro"], REPO / config["libero_config"]
    if not (settings / "config.yaml").is_file() or not checkout.is_dir():
        raise SystemExit(f"no LIBERO-PRO at {checkout}; run scripts/local/fetch_sim_data.sh first")
    os.environ["LIBERO_CONFIG_PATH"] = str(settings)
    if str(checkout) not in sys.path:
        sys.path.insert(0, str(checkout))


def contact_offsets(config: dict, suite: str, names: list[str], required: bool = True):
    """Grasp / release offsets measured on the training demonstrations of the suite's base (None if absent)."""
    from affordance_vla.plan.plan_input import offsets_from_json, with_same_kind
    from affordance_vla.sim.episode import base_suite

    path = REPO / config["offsets"].get(base_suite(suite), "")
    if not path.is_file():
        if required:
            raise SystemExit(f"no contact offsets at {path}; run scripts/local/fetch_sim_data.sh first")
        return None
    return with_same_kind(offsets_from_json(path.read_text()), names)


def object_positions(env, names: list[str]) -> dict[str, np.ndarray]:
    inner = env.env
    return {name: inner.sim.data.body_xpos[inner.obj_body_id[name]].copy() for name in names}


def grasp_targets(offsets, env, names: list[str], target: str) -> Targets:
    from affordance_vla.plan.plan_input import grasp_contact, release_contact
    from affordance_vla.sim.episode import goal_container

    where = object_positions(env, names)
    return Targets(grasp_contact(offsets, target, where[target]),
                   release_contact(offsets, where[goal_container(env, names)]))


def shift_vector(shift_m: float, shift_deg: float) -> np.ndarray:
    angle = math.radians(shift_deg)
    return np.array([shift_m * math.cos(angle), shift_m * math.sin(angle), 0.0])


@dataclass
class PlanGraspController:
    """Follows the plan's contact points (re-read from the simulator until the gripper closes), shifted by `shift`."""

    env: object
    names: list[str]
    target: str
    offsets: object
    settings: GraspSettings
    shift: np.ndarray
    state: GraspState = GraspState()
    held_after_lift: bool | None = None

    def __post_init__(self) -> None:
        self.targets = self._targets()
        inner = self.env.env
        self._gripper, self._object = inner.robots[0].gripper, inner.objects_dict[self.target]

    def _targets(self) -> Targets:
        base = grasp_targets(self.offsets, self.env, self.names, self.target)
        return Targets(base.grasp + self.shift, base.release)

    @property
    def finished(self) -> bool:
        return self.state.phase == "done"

    @property
    def phase(self) -> str:
        return self.state.phase

    def _held(self) -> bool:
        return bool(self.env.env._check_grasp(gripper=self._gripper, object_geoms=self._object))

    def act(self, obs: dict) -> np.ndarray:
        if self.state.phase in ("above", "descend"):  # follow the object until the gripper closes on it
            self.targets = self._targets()
        before = self.state.phase
        action, self.state = next_action(self.state, obs["robot0_eef_pos"], self.targets, self.settings)
        if before == "lift" and self.state.phase != "lift":
            self.held_after_lift = self._held()
        return action


def run_libero_grasp(config: dict, env, suite, task_id: int, episode: int, shift_m: float = 0.0,
                     shift_deg: float = 0.0, record: bool = True, target: str | None = None) -> Episode:
    """One closed-loop scripted grasp on a LIBERO scene already built by `make_env`; returns the Episode with
    extras: held (object in the gripper after the lift), placed (inside the goal region), shift, target."""
    from affordance_vla.sim.episode import DUMMY_ACTION, goal_template, start_episode

    names = sorted(env.env.objects_dict)
    obs = start_episode(env, suite.get_task_init_states(task_id)[episode])
    target = target or config["grasp"].get("object") or env.env.parsed_problem["goal_state"][0][1]
    settings = GraspSettings(**{k: v for k, v in config["grasp"].items() if k != "object"})
    controller = PlanGraspController(env, names, target, contact_offsets(config, config["scene"]["suite"], names),
                                     settings, shift_vector(shift_m, shift_deg))
    camera = HeadlessCamera(env.env.sim, "agentview", 256, 256) if record else None
    try:
        result = run_closed_loop(controller, obs, lambda a: env.step(a.tolist())[0], env.check_success, camera,
                                 MAX_STEPS, settle_action=np.array(DUMMY_ACTION), settle_steps=SETTLE_STEPS)
    finally:
        if camera is not None:
            camera.close()
    template = goal_template(env)
    placed = bool(template and env.env._eval_predicate([template[0], target, template[1]]))
    held = controller.held_after_lift if controller.held_after_lift is not None else controller._held()
    return Episode(result.success, result.steps, result.phases, result.frames,
                   {"held": bool(held), "placed": placed, "shift_m": shift_m, "shift_deg": shift_deg,
                    "target": target, "task": task_id, "episode": episode})
