"""The plan of a direction-variant episode carries the commanded grasp's direction (AFFO-90, S7-2; numpy only).

`label_episode` (S4-1) writes the category-level label of an episode: the contact, and the closing line and approach
read from the category map at that contact. Two grasps of the same contact point then get the same plan. For a
direction variant the plan has to say how this episode takes the contact, so `plan_from_commanded` replaces `closing`
and `approach` by the direction that was commanded, in the base frame at the event step, and keeps the map's values as
`template_closing` / `template_approach`. The contact, motion, turn and per-step fields are untouched, so
`category_plan_table.write_row` reads the result like any other label.

The hand pose of the moved event is read a few steps after the fingers closed, so its direction differs a little from
the commanded one (median 5 deg, up to 33 deg for the demonstrated direction). That event-hand direction stays in the
label as `event_closing` / `event_approach`.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from affordance_vla.affordance.record import canonical_line, unit

COMMANDED_SOURCE = "commanded_grasp"


def plan_from_commanded(
    label: Mapping, base_rot: np.ndarray, closing_world: np.ndarray, approach_world: np.ndarray
) -> dict:
    """A copy of the label arrays whose plan direction is the commanded grasp's (world vectors, turned into the base
    frame by `base_rot`, the base orientation at the event step). Applying it twice gives the same result."""
    for key in ("demo_closing_base", "demo_approach_base"):
        if key not in label:
            raise KeyError(f"the label needs {key} (written by label_episode)")
    rot = np.asarray(base_rot, float)
    closing = unit(rot.T @ np.asarray(closing_world, float))
    approach = unit(rot.T @ np.asarray(approach_world, float))
    out = dict(label)
    if "template_closing" not in out:
        out["template_closing"] = np.asarray(label["closing"], float)
        out["template_approach"] = np.asarray(label["approach"], float)
    if "event_closing" not in out:
        out["event_closing"] = np.asarray(label["demo_closing_base"], float)
        out["event_approach"] = np.asarray(label["demo_approach_base"], float)
    out["demo_closing_base"], out["demo_approach_base"] = closing, approach
    out["closing"], out["approach"] = np.asarray(canonical_line(closing)), approach
    out["plan_source"] = COMMANDED_SOURCE
    return out
