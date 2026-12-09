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
from collections import deque

import numpy as np

from affordance_vla.plan.rc365_plan import APPROACH_STEPS, PlanEvent, no_plan, plan_vector, quat_to_mat
from affordance_vla.plan.rc365_plan_events import part_motion_vectors
from affordance_vla.plan.rc365_pose import event_pose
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
    def __init__(self, stats: dict, task: str, given: str = "true", shift_m: float = 0.10, record_pose: bool = False):
        """`given`: which contact the plan points at ("true", or "moved" by `shift_m`); the result reports both.
        `record_pose` (AFFO-59, off by default): at the first event also record the gripper's approach direction and
        closing line against the plan's (`first_event_pose` in the result)."""
        self.record_pose, self.first_event_pose, self.history = record_pose, None, deque(maxlen=APPROACH_STEPS + 1)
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
        self.first_event_pose = None
        self.history.clear()
        self.steps, self.held, self.touch, self.reach = 0, 0, 0, None
        self.contact_now = None
        self.shift_vec = self.shift = np.zeros(3)
        if self.is_part:
            self.candidates = self._find_parts()
            self.index = self._nearest(obs)
            bodies = {b for b, _ in self.candidates}
            self.part_geom_ids = np.array([g for g in self.rig.part_geoms if self.model.geom_bodyid[g] in bodies])
        else:
            obj = self.env.objects["obj"]
            self._body = self.model.body_name2id(obj.root_body)
            self.geoms = np.array([self.model.geom_name2id(g) for g in obj.contact_geoms])
            self.category = episode_objects(self.env.get_ep_meta(), None, {"obj"})["obj"]["category"]
            self.fallback = self.category not in self.stats["categories"]
        rng = np.random.default_rng(zlib.crc32(f"shift/{seed}".encode()))
        base = self._event(obs).contact
        # the episode's moved plan, drawn for every episode (the result reports the distance to it too)
        self.shift_vec = shifted_contact(rng, base, -np.inf, self.shift_m) - base
        self.shift = self.shift_vec if self.given == "moved" else np.zeros(3)

    # ---- the target ------------------------------------------------------------------------------------------
    def _bodies(self, prefix: str) -> list[int]:
        pattern = re.compile(scan.PART_BODY)
        return [b for b in range(self.model.nbody)
                if (name := self.model.body_id2name(b)) and name.startswith(prefix) and pattern.search(name)]

    def _find_parts(self) -> list[tuple[int, int]]:
        """(body, joint) of every handle or knob that counts as the target: the stove knob of the instruction, the
        faucet's on/off handle (not the temperature joint the handle body also carries), or all handles of the drawer
        or door fixture (a cabinet with two doors: either may be opened, the demonstrators took either)."""
        env, model = self.env, self.model
        suffix = None
        if self.task == "TurnOffStove":
            joint = model.joint_name2id(f"{env.stove.naming_prefix}knob_{env.knob}_joint")
            bodies = [b for b in self._bodies(env.stove.naming_prefix) if scan._joint_above(model, b) == joint]
        elif self.task == "TurnOnSinkFaucet":
            suffix = "handle_joint"
            joint = model.joint_name2id(f"{env.sink.naming_prefix}{suffix}")
            bodies = [b for b in self._bodies(env.sink.naming_prefix) if scan._joint_above(model, b, suffix) == joint]
        else:
            bodies = self._bodies((env.drawer if self.task == "OpenDrawer" else env.fxtr).name)
        found = [(b, scan._joint_above(model, b, suffix)) for b in bodies]
        if not found or any(j is None for _, j in found):
            raise RuntimeError(f"no handle or knob with a joint found for {self.task}")
        return found

    def _nearest(self, obs: dict) -> int:
        """Index of the candidate whose body is nearest to the gripper (the base frame)."""
        position, rotation = self._frame(obs)
        gripper = self._rel(obs)
        gaps = [np.linalg.norm(rotation.T @ (self.data.xpos[b] - position) - gripper) for b, _ in self.candidates]
        return int(np.argmin(gaps))

    @property
    def body(self) -> int:
        return self.candidates[self.index][0] if self.is_part else self._body

    @property
    def joint(self) -> int:
        return self.candidates[self.index][1]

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
            self._world, self._rotation = contact, rotation
            return PlanEvent("grasp", to_base @ (contact - position), approach, closing, np.zeros(3), np.zeros(3))
        body_rot = self.data.xmat[self.body].reshape(3, 3)
        anchor, axis = self.data.xanchor[self.joint], self.data.xaxis[self.joint]
        origin = anchor if stats["reference"] == "anchor" else self.data.xpos[self.body]
        contact = origin + body_rot @ np.array(stats["offset"])
        self._world, self._rotation = contact, rotation
        joint_type = int(self.model.jnt_type[self.joint])
        sign = stats["sign"] if stats["sign_share"] >= 0.65 else 0.0
        kind, motion, turn = part_motion_vectors(joint_type, sign or 1.0, axis, anchor, contact, to_base)
        if not sign and motion[0] > 0:  # doors of either hinge side: the sign that pulls the handle towards the robot
            kind, motion, turn = part_motion_vectors(joint_type, -1.0, axis, anchor, contact, to_base)
        return PlanEvent(kind, to_base @ (contact - position), approach, closing, motion, turn)

    def plan(self, obs: dict) -> np.ndarray:
        """The plan vector for the gripper's current position: the true or the moved contact; none after the event."""
        if self.is_part and self.event_step is None:
            self.index = self._nearest(obs)  # the handle the gripper is closest to counts
        event = self._event(obs)
        event = event.moved(event.contact + self.shift)
        self.contact_now = event.contact
        self.contact_world_now = self._world + self._rotation @ self.shift  # for drawing the plan in the world frame
        return no_plan() if self.event_step is not None else plan_vector(event, self._rel(obs))

    # ---- what the policy did -----------------------------------------------------------------------------------
    def after_step(self, obs: dict, closing: bool) -> None:
        """Called after every environment step with the new observation and whether the action closed the gripper."""
        self.steps += 1
        g1, g2, _ = self.rig.contacts()
        gripper_rel = self._rel(obs)
        self.history.append(np.array(gripper_rel))
        true_contact = self._event(obs).contact
        self.contact_now = true_contact + self.shift
        gap = (np.linalg.norm(gripper_rel - true_contact), np.linalg.norm(gripper_rel - true_contact - self.shift_vec))
        if self.is_part:
            touched = scan._between(g1, g2, self.rig.fingers, self.rig.part_geoms)
            if touched.any() and self.first_part is None:
                k = int(np.flatnonzero(touched)[0])
                geom = g2[k] if g1[k] in self.rig.fingers else g1[k]
                body = int(self.model.geom_bodyid[geom])
                self.first_part = self.model.body_id2name(body)
                self.reach = (self.steps, float(np.linalg.norm(gripper_rel - self.contact_now)),
                              body in {b for b, _ in self.candidates}, gap)
                self._note_pose(obs)
            on_target = scan._between(g1, g2, self.rig.fingers, self.part_geom_ids).any()
            self.touch = self.touch + 1 if on_target else 0
            if self.touch >= scan.MIN_TOUCH_STEPS and self.event_step is None:
                self.event_step = self.steps
        else:
            if closing and self.reach is None:
                self.reach = (self.steps, float(np.linalg.norm(gripper_rel - self.contact_now)), True, gap)
                self._note_pose(obs)
            held = all(scan._between(g1, g2, self.rig.finger[k], self.geoms).any() for k in (0, 1))
            self.held = self.held + 1 if held else 0
            if self.held >= scan.MIN_HOLD_STEPS and self.event_step is None:
                self.event_step = self.steps

    def _note_pose(self, obs: dict) -> None:
        """The pose at the first event (AFFO-59): approach direction and closing line against the plan's."""
        if self.record_pose:
            event = self._event(obs)
            self.first_event_pose = {"step": self.steps, **event_pose(
                np.array(self.history), obs["state.end_effector_rotation_relative"], event.approach, event.closing)}

    def result(self) -> dict:
        """What goes into the episode record under `plan`."""
        step, distance, is_target, gap = self.reach if self.reach else (None, None, None, (None, None))
        return {"given": self.given, "kind": "part" if self.is_part else "grasp", "fallback": self.fallback,
                "category": self.category, "shift": np.round(self.shift, 4).tolist(), "event_step": self.event_step,
                "first_event": ("touch" if self.is_part else "close") if self.reach else None,
                "first_event_step": step, "first_event_distance": distance,
                "reached": None if distance is None else bool(distance <= REACH_M),
                "distance_to_true": gap[0], "distance_to_moved": gap[1],
                "reached_true": None if gap[0] is None else bool(gap[0] <= REACH_M),
                "reached_moved": None if gap[1] is None else bool(gap[1] <= REACH_M),
                "first_part": self.first_part, "first_part_is_target": is_target if self.is_part else None,
                **({"first_event_pose": self.first_event_pose} if self.record_pose else {})}
