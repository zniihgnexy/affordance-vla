"""R0 review: which simulator steps are shown (numpy only; the rule is fixed before the pictures are looked at).

Key frames of an episode with recorded states (20 Hz control, so 20 steps = 1 s):

- `approach`: the first step with the gripper within `APPROACH_M` of the contact the policy was given; if it never gets
  that close, the step of its closest approach;
- `contact`: the first interaction event of the oracle's detector (first finger contact or close command,
  `plan.first_event_step`); if there was none, the step of the closest approach to the given contact;
- `after`: 1 s after `contact` (or the last step);
- `end`: the last recorded step.
"""

from __future__ import annotations

import numpy as np

APPROACH_M = 0.10
STEPS_PER_SECOND = 20
KEY_NAMES = ("approach", "contact", "after", "end")
MAX_VIDEO_S = 20


def query_before(queries: list[dict], step: int) -> dict | None:
    """The latest policy query at or before `step` (the plan the policy had then)."""
    latest = [q for q in queries if q["step"] <= step]
    return latest[-1] if latest else None


def given_contact_at(queries: list[dict], n_steps: int) -> np.ndarray:
    """(n_steps, 3) world contact the policy was given at every step (the first query's before the first query)."""
    out = np.zeros((n_steps, 3))
    for step in range(n_steps):
        q = query_before(queries, step) or queries[0]
        out[step] = q["contact_world"] if q["contact_world"] is not None else np.nan
    return out


def key_steps(eef: np.ndarray, queries: list[dict], first_event: int | None, n_steps: int) -> dict[str, int]:
    """The four key steps of an episode (indices into the recorded states)."""
    dist = np.linalg.norm(eef - given_contact_at(queries, n_steps), axis=1)
    closest = int(np.nanargmin(dist)) if np.isfinite(dist).any() else 0
    near = np.flatnonzero(dist <= APPROACH_M)
    contact = first_event if first_event is not None else closest
    last = n_steps - 1
    return {
        "approach": int(near[0]) if len(near) else closest,
        "contact": int(min(contact, last)),
        "after": int(min(contact + STEPS_PER_SECOND, last)),
        "end": last,
    }


def video_stride(n_steps: int, fps: int, max_seconds: int = MAX_VIDEO_S) -> int:
    """Every how many steps a video frame is taken so that the video is at most `max_seconds` long."""
    return max(2, int(np.ceil(n_steps / (fps * max_seconds))))
