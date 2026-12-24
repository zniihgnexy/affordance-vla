"""Direction variants of one mug-handle grasp: same contact point, another way of taking it (AFFO-90, S7-2; CPU).

The demonstrated grasp (`rc365_cf_sample.Source.grasp`, the gripper pose in the mug's frame at the closing step) is
turned about a line through the middle of the fingertips, so the contact point (the grasp centre) stays where it is:
`yaw`, about the mug's vertical axis (approach axis and closing line both turn), or `roll`, about the hand's own
approach axis (the approach stays, the closing line turns). A variant is named `kind:deg`, e.g. `roll:-45`; `yaw:0`
is the demonstrated direction itself, executed by the script. The arm follows a scripted path to the new grasp
(straight back along the approach axis, then straight in: `rc365_rim.rim_targets` with `standoff: approach`), and the
demonstration's own lift and carry are replayed with the mug in the hand (object-centric retargeting).

`run_direction` returns the record of one attempt: the outcome (the environment's own task check, the reason when it
fails: `arrival`, `knocked`, `not_lifted`, `slipped`, `task_not_done`) and the directions: the commanded ones (the plan)
and the executed ones, measured from the simulator at the closing command (the line between the two fingertips, the
hand's approach axis, the way the hand travelled in the last steps before it).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from affordance_vla.affordance import category_cf as cf
from affordance_vla.affordance.record import line_angle_deg
from affordance_vla.sim import rc365_category_data as data
from affordance_vla.sim import rc365_cf as sim
from affordance_vla.sim import rc365_cf_sample as cs
from affordance_vla.sim import rc365_rim as rim
from affordance_vla.sim import robocasa365 as rc

PATH_STEPS = data.APPROACH_STEPS  # the executed travel is read over the steps before the closing command


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return np.asarray(v, float) / n if n > 1e-9 else np.zeros(3)


KINDS = ("yaw", "roll")


def parse_variant(name: str) -> tuple[str, float]:
    """`roll:-45` -> ("roll", -45.0)."""
    kind, _, deg = name.partition(":")
    if kind not in KINDS or not deg:
        raise ValueError(f"a direction variant looks like yaw:30 or roll:-45, got {name!r}")
    return kind, float(deg)


def turn_grasp(grasp: np.ndarray, up: np.ndarray, kind: str, deg: float) -> tuple[np.ndarray, np.ndarray]:
    """(the grasp turned by `deg` degrees, the grasp centre). Poses are in the mug's frame. `yaw` turns about the line
    along `up` through the grasp centre, `roll` about the hand's approach axis through it; the centre (the middle of
    the fingertips) does not move."""
    centre = (grasp @ np.append(rim.CENTRE_IN_SITE, 1.0))[:3]
    axis = up if kind == "yaw" else grasp[:3, 2]
    return cf.rotate_about_axis(grasp, axis, centre, np.radians(deg)), centre


def turned_grasp(env, src: cs.Source, kind: str, deg: float) -> cs.NewGrasp:
    """The new grasp of a direction variant; `side` and `source_side` are equal, so the instruction is unchanged."""
    rc.set_state(env, src.episode["states"][src.close])
    up = np.asarray(data.object_geometry(env, src.event["object"]).up)
    pose, centre = turn_grasp(src.grasp, up, kind, deg)
    return cs.NewGrasp(pose, "same", "same", {"kind": kind, "deg": deg, "centre_body": centre.tolist()})


def hand_centre(site: np.ndarray) -> np.ndarray:
    return site[:3, :3] @ rim.CENTRE_IN_SITE + site[:3, 3]


def executed_directions(env, states: np.ndarray, close_exec: int) -> dict[str, list]:
    """World directions measured at the closing command of the executed states: `closing` (the line between the two
    fingertips), `approach` (the hand's approach axis) and `path` (the hand centre's travel over the `PATH_STEPS` steps
    before; zeros when it moved less than 5 mm)."""
    first = max(close_exec - PATH_STEPS, 0)
    rc.set_state(env, states[first])
    before = hand_centre(sim.site_pose(env))
    rc.set_state(env, states[close_exec])
    site = sim.site_pose(env)
    tips = rim.tip_positions(env)
    travel = hand_centre(site) - before
    path = _unit(travel) if np.linalg.norm(travel) >= data.MIN_APPROACH_M else np.zeros(3)
    return {
        "closing": _unit(tips[0] - tips[1]).tolist(),
        "approach": site[:3, 2].tolist(),
        "path": path.tolist(),
    }


def _angle(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(a @ b, -1.0, 1.0))))


def direction_errors(plan: dict[str, np.ndarray], executed: dict[str, list]) -> dict[str, float]:
    """Angles in degrees between the commanded and the executed direction: the closing line (undirected, 0 to 90), the
    approach axis and the path (vectors, 0 to 180; the path is NaN when the hand barely moved)."""
    path = np.asarray(executed["path"])
    return {
        "closing_err_deg": float(line_angle_deg(plan["closing"], executed["closing"])),
        "approach_err_deg": _angle(plan["approach"], np.asarray(executed["approach"])),
        "path_err_deg": _angle(plan["approach"], path) if np.linalg.norm(path) else float("nan"),
    }


def run_direction(env, src: cs.Source, variant: str, p: dict) -> tuple[dict, cs.NewGrasp, sim.Rollout]:
    """One attempt: the demonstrated grasp turned as `variant` says, scripted arrival, demonstrated carry. `p`: the keys
    of `rim.rim_targets` (pre_height_m, blend_*, descend_len, standoff) and of `rim.classify` (lift_min_m, hold_gap_m,
    knock_m, knock_deg, slip_lift_m). Returns (record, new grasp, rollout)."""
    kind, deg = parse_variant(variant)
    new = turned_grasp(env, src, kind, deg)
    start = src.obj[src.close]
    grasp = start @ new.pose
    targets = rim.rim_targets(src, SimpleNamespace(pose=start), grasp, p)
    roll = sim.execute(env, src.episode, targets, src.close)
    states = np.asarray(roll.states)
    close_exec = src.close + roll.holds
    release_exec = (src.release if src.release is not None else len(states)) + roll.holds
    tracks = rim.tracks(env, states, src.body, np.asarray(new.info["centre_body"]))
    out = rim.classify(roll, tracks, close_exec, release_exec, p)
    held, out["held"] = out["success"], out["success"]
    out["success"] = bool(roll.success)  # kept samples: the environment's own task check
    if roll.success:
        out["reason"] = "ok"
    elif held:
        out["reason"] = "task_not_done"
    plan = {"closing": grasp[:3, 0], "approach": grasp[:3, 2]}
    executed = executed_directions(env, states, close_exec)
    out |= {
        "variant": variant,
        "kind": kind,
        "deg": deg,
        "holds": roll.holds,
        "hold_converged": roll.hold_converged,
        "arrival_err_m_rad": list(roll.arrival_err),
        "close_step": close_exec,
        "release_step": release_exec,
        "plan_world": {k: v.tolist() for k, v in plan.items()},
        "executed_world": executed,
        **direction_errors(plan, executed),
    }
    return out, new, roll
