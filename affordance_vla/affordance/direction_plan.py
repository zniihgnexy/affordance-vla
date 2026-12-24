"""The plan of a direction-variant episode carries the grasp's own direction (AFFO-90, S7-2; numpy only).

`label_episode` (S4-1) writes the category-level label of an episode: the contact, and the closing line and approach
read from the category map at that contact. Two grasps of the same contact point then get the same plan. For a
direction variant the plan has to say how this episode takes the contact, so `plan_with_grasp_direction` replaces
`closing` and `approach` by the grasp's own direction in the base frame (`demo_closing_base`, `demo_approach_base`,
which `label_episode` reads from the moved event, i.e. from the commanded grasp) and keeps the map's values as
`template_closing` / `template_approach`. The contact, motion, turn and per-step fields are untouched, so
`category_plan_table.write_row` reads the result like any other label.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from affordance_vla.affordance.record import canonical_line, unit

PLAN_SOURCE = "grasp_direction"


def plan_with_grasp_direction(label: Mapping) -> dict:
    """A copy of the label arrays whose plan direction is the grasp's own."""
    for key in ("demo_closing_base", "demo_approach_base"):
        if key not in label:
            raise KeyError(f"the label needs {key} (written by label_episode from the commanded grasp)")
    out = dict(label)
    out["template_closing"] = np.asarray(label["closing"], float)
    out["template_approach"] = np.asarray(label["approach"], float)
    out["closing"] = np.asarray(canonical_line(unit(label["demo_closing_base"])))
    out["approach"] = unit(label["demo_approach_base"])
    out["plan_source"] = PLAN_SOURCE
    return out
