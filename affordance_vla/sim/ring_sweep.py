"""The interaction sphere swept along a drawer's whole travel (AFFO-45; CPU).

For one grasp frame fixed in the part (the drawer's handle), the gripper proxy (`ring_proxy.Proxy`: hand and fingers,
no arm) is carried with the part while the drawer's joint goes from its current value to q*. At every step the
clearance of finger 1, finger 2 and the palm is the smallest `mj_geomDistance` to every collision geom that is not
the target (the handle), the robot or a free object: a negative value is a penetration. The distance is the one
`rc365_sphere.SphereRig.clearance` uses, so a clearance here and there mean the same thing.

The scene is moved kinematically on a copy of the data (`mj_kinematics`): the drawer's contents that rest on it do
not follow, and nothing is simulated. The proxy's geom poses are written over the robot gripper's in that copy.
Not covered: whether an arm can reach the frame or would hit something on the way (the planner checks that).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CAP_M = 0.10  # distances beyond this are not asked for
ROBOT_TOP_PREFIXES = ("robot0", "mobilebase", "gripper0")
TOP_EXCLUDED_SUFFIXES = ("eef_target",)


@dataclass
class SweepResult:
    progress: np.ndarray  # (n,) 0 at the current joint value, 1 at q*
    q: np.ndarray  # (n,) joint values, metres
    clearance: np.ndarray  # (n, 3) finger 1, finger 2, palm; capped at CAP_M
    blocker: np.ndarray  # (n, 3) geom id nearest to each part (-1 when nothing is within the cap)
    static: np.ndarray | None = None  # (n, 3) as `clearance`, against the geoms that do not move with the joint only
    static_blocker: np.ndarray | None = None


def subtree(model, root: int) -> np.ndarray:
    """Body ids of `root` and everything below it."""
    parent = np.asarray(model.body_parentid)
    inside = np.zeros(model.nbody, dtype=bool)
    inside[root] = True
    for body in range(root + 1, model.nbody):  # a child always has a higher id than its parent
        inside[body] = inside[parent[body]]
    return np.flatnonzero(inside)


def robot_geom_mask(model) -> np.ndarray:
    """Which geoms belong to the robot (or its end-effector targets): the top-level body they sit under says so."""
    parent = np.asarray(model.body_parentid)
    top = np.arange(model.nbody)
    for body in range(model.nbody):
        top[body] = body if parent[body] == 0 else top[parent[body]]
    names = [model.body(int(b)).name for b in range(model.nbody)]
    robot = np.array([names[t].startswith(ROBOT_TOP_PREFIXES) or names[t].endswith(TOP_EXCLUDED_SUFFIXES) for t in top])
    return robot[np.asarray(model.geom_bodyid)]


def obstacle_geoms(model, target_body: int) -> np.ndarray:
    """Collision geoms that count as obstacles: solid, not under `target_body`, not of the robot or its targets,
    not of a free object (a body with a free joint, or below one)."""
    parent = np.asarray(model.body_parentid)
    free_root = np.zeros(model.nbody, dtype=bool)
    for body in range(model.nbody):
        adr, num = model.body_jntadr[body], model.body_jntnum[body]
        free_root[body] = any(model.jnt_type[j] == 0 for j in range(adr, adr + num))
    under_free = np.zeros(model.nbody, dtype=bool)
    for body in range(model.nbody):
        under_free[body] = free_root[body] or (body > 0 and under_free[parent[body]])
    solid = (model.geom_contype != 0) | (model.geom_conaffinity != 0)
    body_of = np.asarray(model.geom_bodyid)
    drop = robot_geom_mask(model) | under_free[body_of] | np.isin(body_of, subtree(model, target_body))
    return np.flatnonzero(solid & ~drop)


def sweep(
    model,
    qpos0: np.ndarray,
    joint: int,
    q_values: np.ndarray,
    part_body: int,
    proxy,
    frame_in_part: tuple[np.ndarray, np.ndarray],
    others: np.ndarray,
    cap: float = CAP_M,
) -> SweepResult:
    """Clearance of the proxy at `frame_in_part` = (origin (3,), rot (3, 3)) along `q_values` of `joint`. The geoms
    below the joint's body move with the part: their clearance does not depend on the travel (the proxy moves with
    them); `static` is the clearance to the others, the part of the picture that changes along the travel."""
    import mujoco

    data = mujoco.MjData(model)
    data.qpos[:] = qpos0
    adr = int(model.jnt_qposadr[joint])
    origin_p, rot_p = (np.asarray(x, dtype=float) for x in frame_in_part)
    groups = [proxy.geoms[proxy.part == k] for k in range(3)]
    rbound = np.asarray(model.geom_rbound)[others]
    plane = np.asarray(model.geom_type)[others] == 0
    moving = np.isin(np.asarray(model.geom_bodyid)[others], subtree(model, int(model.jnt_bodyid[joint])))
    out = np.full((len(q_values), 3), cap)
    who = np.full((len(q_values), 3), -1, dtype=int)
    out_s, who_s = out.copy(), who.copy()
    fromto = np.zeros(6)
    for k, q in enumerate(q_values):
        data.qpos[adr] = q
        mujoco.mj_kinematics(model, data)
        body_pos, body_rot = data.xpos[part_body], data.xmat[part_body].reshape(3, 3)
        origin, rot = body_pos + body_rot @ origin_p, body_rot @ rot_p
        proxy.place(data, origin, rot)
        gap = np.linalg.norm(data.geom_xpos[others] - origin, axis=1) - rbound - proxy.reach
        near = (gap < cap) | plane
        for part, geoms in enumerate(groups):
            for a in geoms:
                for b, is_moving in zip(others[near], moving[near]):
                    d = mujoco.mj_geomDistance(model, data, int(a), int(b), cap, fromto)
                    if d < out[k, part]:
                        out[k, part], who[k, part] = d, int(b)
                    if not is_moving and d < out_s[k, part]:
                        out_s[k, part], who_s[k, part] = d, int(b)
    progress = np.linspace(0.0, 1.0, len(q_values)) if len(q_values) > 1 else np.zeros(1)
    return SweepResult(progress, np.asarray(q_values, dtype=float), out, who, out_s, who_s)


def q_steps(q0: float, q_target: float, step_m: float) -> np.ndarray:
    """Joint values from q0 to q_target, at most `step_m` apart, both ends included."""
    n = max(int(np.ceil(abs(q_target - q0) / step_m)), 1)
    return np.linspace(q0, q_target, n + 1)


def feasible_intervals(progress: np.ndarray, clearance: np.ndarray, threshold: float) -> list[list[float]]:
    """Progress intervals where `clearance` (n,) is above `threshold`; the ends are interpolated linearly between the
    two samples around the crossing."""
    above = clearance > threshold
    intervals: list[list[float]] = []
    start = None
    for i in range(len(progress)):
        if above[i] and start is None:
            start = progress[i] if i == 0 else _cross(progress, clearance, i - 1, i, threshold)
        if start is not None and (not above[i] or i == len(progress) - 1):
            end = progress[i] if above[i] else _cross(progress, clearance, i - 1, i, threshold)
            intervals.append([float(start), float(end)])
            start = None
    return intervals


def _cross(progress: np.ndarray, clearance: np.ndarray, i: int, j: int, threshold: float) -> float:
    c0, c1 = clearance[i], clearance[j]
    if c0 == c1:
        return float(progress[j])
    return float(progress[i] + (progress[j] - progress[i]) * (threshold - c0) / (c1 - c0))


def summarise(result: SweepResult, threshold: float, geom_name, static: bool = False) -> dict:
    """The record's feasibility fields from a sweep: minimum over travel and parts, where, which part, which geom.
    With `static`, from the clearance to the geoms that do not move with the joint."""
    clearance, blocker = (result.static, result.static_blocker) if static else (result.clearance, result.blocker)
    smallest = clearance.min(axis=1)
    i = int(np.argmin(smallest))
    part = int(np.argmin(clearance[i]))
    intervals = feasible_intervals(result.progress, smallest, threshold)
    complete = bool(len(intervals) == 1 and intervals[0][0] <= 0.0 and intervals[0][1] >= 1.0)
    blocked = np.flatnonzero(smallest <= threshold)
    return {
        "min_clearance": float(smallest[i]),
        "min_at_progress": float(result.progress[i]),
        "min_part": ("finger1", "finger2", "palm")[part],
        "min_blocker": geom_name(int(blocker[i, part])) if blocker[i, part] >= 0 else "",
        "feasible": intervals,
        "complete": complete,
        "first_blocked": None if complete else float(result.progress[blocked[0]]) if len(blocked) else None,
    }
