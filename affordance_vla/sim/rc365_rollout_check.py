# ruff: noqa: E501
"""Is the robot-base frame of a recorded plan the one the Mac draws it in? (AFFO-25 left this open for real rollouts, AFFO-41.)

The evaluation of AFFO-20 wrote, at every policy query, the plan's contact in the base frame (`contact`) and in the world frame
(`contact_world`, computed on the server from the simulator state), and the plan's directions in the base frame. The viewer draws the
directions with the base rotation of the replayed state (`rc365_rollout_draw.base_rotation`). Three checks on the replayed states:

1. **Contact:** `R @ contact + origin` equals `contact_world`, at every query (R = the base body's rotation, as drawn; origin = the arm
   mount `robot0_link0`; the base body's own origin is 0.70 m lower, which is the only difference found: `origin_offset_m`).
2. **Part tasks, motion:** the plan's motion direction `R @ plan[12:15]` points the way the touched part moved in the episode
   (cosine with the displacement of the part's body between the first plan and the end; only meaningful if the part moved).
3. **Part tasks, contact on the part:** the distance of `contact_world` from the touched part's body at the first plan.

Pure geometry on states the evaluation recorded; no policy runs.
"""

from __future__ import annotations

import numpy as np

from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.rc365_rollout_draw import BASE_BODY, PLAN_SLICES, base_rotation

ORIGIN_BODY = "robot0_link0"  # the arm's mount: the origin of the plan's base frame (0.70 m above BASE_BODY's origin; same rotation)


def _body_position(env, name: str) -> np.ndarray | None:
    model = env.sim.model
    try:
        return np.asarray(env.sim.data.body_xpos[model.body_name2id(name)], dtype=float).copy()
    except (ValueError, KeyError):
        return None


def check_frame(env, rollout, episode: dict) -> dict:
    """The three checks above for one recorded rollout (env of its task; the scene is rebuilt here)."""
    rc.reset_to_episode(env, episode)
    queries = [q for q in rollout.info.get("plan_queries", []) if np.asarray(q["plan"])[PLAN_SLICES["kind"]].any()]
    states = episode["states"]
    contact_errors, offsets = [], []
    for query in queries:
        rc.set_state(env, states[min(query["step"], len(states) - 1)])
        predicted = base_rotation(env) @ np.asarray(query["contact"], dtype=float) + _body_position(env, ORIGIN_BODY)
        contact_errors.append(float(np.linalg.norm(predicted - np.asarray(query["contact_world"], dtype=float))))
        offsets.append(float(np.linalg.norm(_body_position(env, ORIGIN_BODY) - _body_position(env, BASE_BODY))))
    out = {"rollout": rollout.name, "queries_with_plan": len(queries),
           "contact_error_m_max": max(contact_errors) if contact_errors else None,
           "origin_offset_m": offsets[0] if offsets else None}
    part = (rollout.info.get("plan") or {}).get("first_part")
    if not queries or not part:
        return out
    first = queries[0]["step"]
    rc.set_state(env, states[first])
    start, rotation = _body_position(env, part), base_rotation(env)
    if start is None:
        return {**out, "part": part, "part_found": False}
    out.update(part=part, part_found=True,
               contact_to_part_m=float(np.linalg.norm(start - np.asarray(queries[0]["contact_world"], dtype=float))))
    rc.set_state(env, states[-1])
    moved = _body_position(env, part) - start
    out["part_moved_m"] = float(np.linalg.norm(moved))
    motion = rotation @ np.asarray(queries[0]["plan"], dtype=float)[PLAN_SLICES["motion"]]
    if out["part_moved_m"] > 0.02 and np.linalg.norm(motion) > 0:
        out["motion_cosine"] = float(motion @ moved / (np.linalg.norm(motion) * np.linalg.norm(moved)))
    return out
