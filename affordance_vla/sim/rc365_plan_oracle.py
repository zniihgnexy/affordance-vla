"""The ground-truth plan during a closed-loop episode (AFFO-20; simulator, CPU): what the policy is told and did.

At every policy query `plan(obs)` returns the plan of the task's next interaction event, built from the simulator's
current state and the pretrain statistics of `rc365_plan_stats.py` (`$W/runs/rc365_plan/plan_stats_v1.json`):

- part tasks: the target handle or knob (drawer / door: the fixture's handle nearest to the gripper at the start;
  stove: the knob of the instruction; faucet: its handle), the contact at the mean pretrain offset in the part's own
  frame (from the joint anchor or the handle's origin, whichever scattered less), moved with the part's current pose;
  motion and turn from the joint's current axis and the pretrain sign (for door hinges, whose sign differs between
  left and right doors, the sign that pulls the handle towards the robot);
- pick tasks: the object's pose plus the mean pretrain grasp offset of its category in the object's frame; a category
  with too few grasps falls back to the object's centre (`fallback` in the result);
- approach direction and closing line: the pretrain mean of the task, in the base frame.

The plan is none after the event (both fingers on the object for 5 steps, or 3 steps of finger contact with the target
part), as in training. `given="moved"` shifts the contact by `shift_m` in a direction drawn from the episode seed
(`shifted_contact`), so the plan points somewhere the demonstrations never went. `after_step` records, at the first
close command (pick) or the first finger contact with any handle or knob (parts), how far the gripper is from the
plan's contact.
"""
from __future__ import annotations

import re
import zlib

import numpy as np

from affordance_vla.plan.rc365_plan import PlanEvent, no_plan, plan_vector, quat_to_mat
from affordance_vla.plan.rc365_plan_events import part_motion_vectors
from affordance_vla.sim import rc365_scan as scan
from affordance_vla.sim.rc365_episodes import episode_objects
from affordance_vla.training.rc365_plan_samples import shifted_contact

REACH_M = 3e-2  # the gripper counts as having reached the contact within 3 cm
TARGET_RULES = ("true", "moved")


def inner_env(env):
    """The robosuite environment under the gym wrappers (or the environment itself)."""
    inner = getattr(env, "unwrapped", env)
    return inner if hasattr(inner, "sim") else inner.env


class PlanOracle:
    def __init__(self, stats: dict, task: str, given: str = "true", shift_m: float = 0.10):
        if given not in TARGET_RULES:
            raise ValueError(f"given must be one of {TARGET_RULES}, got {given!r}")
        self.stats, self.task, self.given, self.shift_m = stats[task], task, given, shift_m
        self.is_part = self.stats["kind"] == "part"

    # ---- episode start -------------------------------------------------------------------------------------
    def reset(self, env, seed: int, obs: dict) -> None:
        self.env = inner_env(env)
        self.model, self.data = self.env.sim.model, self.env.sim.data
        self.rig = scan.Rig(self.env)
        self.fallback, self.category = False, None
        self.event_step = self.reach_step = self.first_part = None
        self.steps, self.held, self.touch, self.reach = 0, 0, 0, None
        self.contact_now = None
        self.shift = np.zeros(3)
        if self.is_part:
            self.body, self.joint = self._find_part(obs)
            self.part_geom_ids = np.array([g for g in self.rig.part_geoms if self.model.geom_bodyid[g] == self.body])
        else:
            obj = self.env.objects["obj"]
            self.body = self.model.body_name2id(obj.root_body)
            self.geoms = np.array([self.model.geom_name2id(g) for g in obj.contact_geoms])
            self.category = episode_objects(self.env.get_ep_meta(), None, {"obj"})["obj"]["category"]
            self.fallback = self.category not in self.stats["categories"]
        if self.given == "moved":
            rng = np.random.default_rng(zlib.crc32(f"shift/{seed}".encode()))
            base = self._event(obs).contact
            self.shift = shifted_contact(rng, base, -np.inf, self.shift_m) - base

    # ---- the target ------------------------------------------------------------------------------------------
    def _bodies(self, prefix: str) -> list[int]:
        pattern = re.compile(scan.PART_BODY)
        return [b for b in range(self.model.nbody)
                if (name := self.model.body_id2name(b)) and name.startswith(prefix) and pattern.search(name)]

    def _find_part(self, obs: dict) -> tuple[int, int]:
        """(body, joint) of the target part."""
        env = self.env
        if self.task == "TurnOffStove":
            joint = self.model.joint_name2id(f"{env.stove.naming_prefix}knob_{env.knob}_joint")
            bodies = [b for b in self._bodies(env.stove.naming_prefix) if scan._joint_above(self.model, b) == joint]
        elif self.task == "TurnOnSinkFaucet":
            joint = self.model.joint_name2id(f"{env.sink.naming_prefix}handle_joint")
            bodies = [b for b in self._bodies(env.sink.naming_prefix) if scan._joint_above(self.model, b) == joint]
        else:
            fixture = env.drawer if self.task == "OpenDrawer" else env.fxtr
            bodies = self._bodies(fixture.name)
        if not bodies:
            raise RuntimeError(f"no handle or knob body found for {self.task}")
        position, rotation = self._frame(obs)
        gripper = self._rel(obs)
        nearest = min(bodies, key=lambda b: np.linalg.norm(rotation.T @ (self.data.xpos[b] - position) - gripper))
        return nearest, scan._joint_above(self.model, nearest)

    # ---- frames ----------------------------------------------------------------------------------------------
    def _frame(self, obs: dict) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(obs["state.base_position"], dtype=float), quat_to_mat(obs["state.base_rotation"])

    def _rel(self, obs: dict) -> np.ndarray:
        return np.asarray(obs["state.end_effector_position_relative"], dtype=float)

    # ---- the plan --------------------------------------------------------------------------------------------
    def _event(self, obs: dict) -> PlanEvent:
        position, rotation = self._frame(obs)
        to_base = rotation.T
        stats = self.stats
        approach, closing = np.array(stats["approach"]), np.array(stats["closing"])
        if not self.is_part:
            body_rot = self.data.xmat[self.body].reshape(3, 3)
            info = stats["categories"].get(self.category)
            offset = np.array(info["offset"]) if info else np.zeros(3)
            contact = self.data.xpos[self.body] + body_rot @ offset
            return PlanEvent("grasp", to_base @ (contact - position), approach, closing, np.zeros(3), np.zeros(3))
        body_rot = self.data.xmat[self.body].reshape(3, 3)
        anchor, axis = self.data.xanchor[self.joint], self.data.xaxis[self.joint]
        origin = anchor if stats["reference"] == "anchor" else self.data.xpos[self.body]
        contact = origin + body_rot @ np.array(stats["offset"])
        joint_type = int(self.model.jnt_type[self.joint])
        sign = stats["sign"] if stats["sign_share"] >= 0.65 else 0.0
        kind, motion, turn = part_motion_vectors(joint_type, sign or 1.0, axis, anchor, contact, to_base)
        if not sign and motion[0] > 0:  # doors of either hinge side: the sign that pulls the handle towards the robot
            kind, motion, turn = part_motion_vectors(joint_type, -1.0, axis, anchor, contact, to_base)
        return PlanEvent(kind, to_base @ (contact - position), approach, closing, motion, turn)

    def plan(self, obs: dict) -> np.ndarray:
        """The plan vector for the gripper's current position: the true or the moved contact; none after the event."""
        event = self._event(obs)
        event = event.moved(event.contact + self.shift)
        self.contact_now = event.contact
        return no_plan() if self.event_step is not None else plan_vector(event, self._rel(obs))

    # ---- what the policy did -----------------------------------------------------------------------------------
    def after_step(self, obs: dict, closing: bool) -> None:
        """Called after every environment step with the new observation and whether the action closed the gripper."""
        self.steps += 1
        g1, g2, _ = self.rig.contacts()
        gripper_rel = self._rel(obs)
        self.contact_now = self._event(obs).contact + self.shift
        if self.is_part:
            touched = scan._between(g1, g2, self.rig.fingers, self.rig.part_geoms)
            if touched.any() and self.first_part is None:
                k = int(np.flatnonzero(touched)[0])
                geom = g2[k] if g1[k] in self.rig.fingers else g1[k]
                body = int(self.model.geom_bodyid[geom])
                self.first_part = self.model.body_id2name(body)
                self.reach = (self.steps, float(np.linalg.norm(gripper_rel - self.contact_now)), body == self.body)
            on_target = scan._between(g1, g2, self.rig.fingers, self.part_geom_ids).any()
            self.touch = self.touch + 1 if on_target else 0
            if self.touch >= scan.MIN_TOUCH_STEPS and self.event_step is None:
                self.event_step = self.steps
        else:
            if closing and self.reach is None:
                self.reach = (self.steps, float(np.linalg.norm(gripper_rel - self.contact_now)), True)
            held = all(scan._between(g1, g2, self.rig.finger[k], self.geoms).any() for k in (0, 1))
            self.held = self.held + 1 if held else 0
            if self.held >= scan.MIN_HOLD_STEPS and self.event_step is None:
                self.event_step = self.steps

    def result(self) -> dict:
        """What goes into the episode record under `plan`."""
        step, distance, is_target = self.reach if self.reach else (None, None, None)
        return {"given": self.given, "kind": "part" if self.is_part else "grasp", "fallback": self.fallback,
                "category": self.category, "shift": np.round(self.shift, 4).tolist(), "event_step": self.event_step,
                "first_event": ("touch" if self.is_part else "close") if self.reach else None,
                "first_event_step": step, "first_event_distance": distance,
                "reached": None if distance is None else bool(distance <= REACH_M),
                "first_part": self.first_part, "first_part_is_target": is_target if self.is_part else None}
