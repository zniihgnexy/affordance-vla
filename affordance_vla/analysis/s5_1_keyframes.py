"""Key frames of an S5-1 episode for the review pack (AFFO-66; numpy only).

Standard v1, panel G: four key frames, "approach, contact, 1 s after contact, end". Steps are environment steps (20 Hz). `contact` is
the first interaction event the oracle saw (`plan.first_event_step`: the first close command for the mug, the first finger contact with a
handle for the drawer); when there was none, it is the step of the gripper's closest approach to the true contact point, and the frame
says so (`contact_kind == "closest approach"`). `approach` is APPROACH_LEAD steps before it (at least step 0), `post` is POST_STEPS
(1 s) after it (at most the last step).
"""
from __future__ import annotations

import numpy as np

CONTROL_HZ = 20
APPROACH_LEAD = 30
POST_STEPS = CONTROL_HZ  # 1 s


def key_steps(steps: int, first_event_step: int | None, eef_world: np.ndarray | None, true_point_world) -> dict:
    """The four key steps of an episode of `steps` environment steps, and how the contact step was found."""
    last = max(0, steps)
    if first_event_step is not None:
        contact, kind = int(min(first_event_step, last)), "event"
    elif eef_world is not None and true_point_world is not None and len(eef_world):
        gap = np.linalg.norm(np.asarray(eef_world, float) - np.asarray(true_point_world, float), axis=1)
        contact, kind = int(np.argmin(gap)), "closest approach"
    else:
        contact, kind = last // 2, "no data"
    return {"approach": max(0, contact - APPROACH_LEAD), "contact": contact, "post": min(last, contact + POST_STEPS),
            "end": last, "contact_kind": kind}


def frame_index(step: int, every: int = 2) -> int:
    """Index of the recorded video frame of an environment step (the gallery keeps every `every`-th step)."""
    return step // every


def distance_curves(eef_world: np.ndarray, plan_contact_world: np.ndarray | None, true_point_world) -> dict:
    """Panel F3: distance (m) per environment step from the gripper to the plan's contact and to the true contact point."""
    eef = np.asarray(eef_world, float)
    true = np.linalg.norm(eef - np.asarray(true_point_world, float), axis=1)
    plan = None if plan_contact_world is None else np.linalg.norm(eef - np.asarray(plan_contact_world, float), axis=1)
    return {"to_true": true, "to_plan": plan}
