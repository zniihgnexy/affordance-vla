"""Closed-loop execution of a retargeted gripper path in the RoboCasa365 simulator (AFFO-63, S4-1; CPU).

The action of the environment (`env.step`) is 12-d: eef position delta 0:3 and rotation delta 3:6 (in the base frame,
gains `POS_GAIN` m and `ROT_GAIN` rad per unit, measured on the human demonstrations), gripper 6 (-1 open, +1 close),
base 7:10, torso 10, mode 11 (-1 arm). A demonstration is replayed with the arm part replaced by a tracker of the
target pose of every step; base, torso, mode and gripper come from the source. Before the first closing command the
tracker waits (`hold`) until the gripper is on the new grasp pose, so a late arrival does not close on air.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from affordance_vla.affordance import category_cf as cf
from affordance_vla.sim import robocasa365 as rc

POS_GAIN = 0.0115  # metres per action unit
ROT_GAIN = 0.11  # radians per action unit
KP = 0.9  # fraction of the error asked for in one step
HOLD_POS_M = 0.012
HOLD_ROT_RAD = 0.10
HOLD_MAX_STEPS = 60
PRE_CLOSE_STEPS = 80  # the first closing command is searched this many steps before the event


def pick_event(result: dict, task: str) -> dict | None:
    """The event the category label and the counterfactuals are about: the part touch of a drawer, the first
    lifted mug grasp (the plan table of AFFO-20)."""
    for e in result["events"]:
        if task == "OpenDrawer" and e["kind"] == "part":
            return e
        if task == "CoffeeSetupMug" and e["kind"] == "object" and e["category"] == "mug" and e["lift_m"] >= 0.03:
            return e
    return None


def event_body(env, event: dict) -> int:
    """Body id of the event's part, or of the grasped object."""
    m = env.sim.model
    if event["kind"] == "part":
        return m.body_name2id(event["part"])
    return m.body_name2id(env.objects[event["object"]].root_body)


def site_pose(env) -> np.ndarray:
    sid = env.robots[0].eef_site_id["right"]
    d = env.sim.data
    return cf.make_pose(d.site_xmat[sid].reshape(3, 3), d.site_xpos[sid])


def body_pose(env, body: int) -> np.ndarray:
    d = env.sim.data
    return cf.make_pose(d.xmat[body].reshape(3, 3), d.xpos[body])


def base_pose(env) -> np.ndarray:
    return body_pose(env, env.sim.model.body_name2id("mobilebase0_base"))


def source_poses(env, episode: dict, body: int) -> tuple[np.ndarray, np.ndarray]:
    """(T, 4, 4) world poses of the gripper site and of `body` along the demonstration (state replay, no stepping)."""
    eef, obj = [], []
    for state in episode["states"]:
        rc.set_state(env, state)
        eef.append(site_pose(env))
        obj.append(body_pose(env, body))
    return np.asarray(eef), np.asarray(obj)


def closing_step(actions: np.ndarray, event: int) -> int:
    """First closing command (gripper 6 > 0) at or after `event - PRE_CLOSE_STEPS`; the event if there is none."""
    lo = max(event - PRE_CLOSE_STEPS, 0)
    hits = np.where(actions[lo:, 6] > 0)[0]
    return int(lo + hits[0]) if len(hits) else int(event)


def opening_step(actions: np.ndarray, close: int) -> int | None:
    """First opening command after `close`, None if the gripper stays closed."""
    hits = np.where(actions[close:, 6] <= 0)[0]
    return int(close + hits[0]) if len(hits) else None


def track(env, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Arm action (position 3, rotation 3) that moves the gripper site towards the world pose `target`."""
    cur, base = site_pose(env), base_pose(env)
    pos = base[:3, :3].T @ (target[:3, 3] - cur[:3, 3]) / POS_GAIN
    rot = base[:3, :3].T @ Rotation.from_matrix(target[:3, :3] @ cur[:3, :3].T).as_rotvec() / ROT_GAIN
    return np.clip(KP * pos, -1.0, 1.0), np.clip(KP * rot, -1.0, 1.0)


@dataclass
class Rollout:
    actions: list = field(default_factory=list)
    states: list = field(default_factory=list)  # flat simulator state before every action
    success: bool = False
    success_step: int | None = None
    holds: int = 0
    hold_converged: bool = True
    arrival_err: tuple = (0.0, 0.0)
    final_err: tuple = (0.0, 0.0)
    steps_source: int = 0


def _step(env, action: np.ndarray, out: Rollout) -> None:
    out.states.append(env.sim.get_state().flatten())
    env.step(action)
    out.actions.append(action.copy())
    if out.success_step is None and env._check_success():
        out.success_step = len(out.actions)


def execute(env, episode: dict, targets: np.ndarray, close: int) -> Rollout:
    """Replay `episode` from its first state with the arm tracking `targets[t + 1]` at step t (closed loop).

    `targets`: (T, 4, 4) world poses (T = number of states). At step `close` (the first closing command of the
    source) the tracker holds, gripper open and base still, until the pose error is below `HOLD_*` or
    `HOLD_MAX_STEPS` steps passed.
    """
    rc.reset_to_episode(env, episode)
    src = episode["actions"]
    out = Rollout(steps_source=len(src))
    for t in range(len(src)):
        if t == close:
            hold = np.zeros(12)
            hold[11] = src[t, 11]
            hold[6] = src[max(t - 1, 0), 6]
            for _ in range(HOLD_MAX_STEPS):
                err = cf.pose_error(site_pose(env), targets[t])
                if err[0] < HOLD_POS_M and err[1] < HOLD_ROT_RAD:
                    break
                hold[:3], hold[3:6] = track(env, targets[t])
                _step(env, hold, out)
                out.holds += 1
            err = cf.pose_error(site_pose(env), targets[t])
            out.arrival_err = err
            out.hold_converged = err[0] < HOLD_POS_M and err[1] < HOLD_ROT_RAD
        action = src[t].copy()
        action[:3], action[3:6] = track(env, targets[min(t + 1, len(targets) - 1)])
        _step(env, action, out)
    out.success = bool(env._check_success())
    out.final_err = cf.pose_error(site_pose(env), targets[-1])
    return out
