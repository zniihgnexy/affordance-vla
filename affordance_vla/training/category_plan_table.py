"""Plan-table rows from category-level labels (AFFO-66, S5-1; CPU only, numpy).

The plan table of AFFO-20 (`rc365_plan_data.PlanTable`, one npz per labelled human demonstration) holds, per episode, the
event of the plan (kind, contact, approach, closing, motion, turn, event_step) and the per-step plan vectors. S4-1 labels
the same demonstrations, and its counterfactual episodes, at category level (`category_event.npz`,
`category_labels/episode_*.npz`) with exactly these event fields. `table_arrays` turns one such label into a table row by the
rule of `scripts/rc365/build_plan_table.py` (`episode_plans`: the event's plan up to and including its step, none after), so
a K-GT run reads category labels through the loader that F reads per-demonstration labels through.
"""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

import numpy as np

from affordance_vla.plan.rc365_plan import KINDS, PlanEvent, canonical_line, episode_plans

# `closing` is written in the sign convention of rc365_plan.canonical_line (see table_arrays)
# The frames: S4-1's labels are in the base BODY's frame (`rc365_afford_labels.base_pose`, the S2-1 heads' frame); the plan
# vectors, `rel` (the gripper) and the policy live in the OBSERVATION's base frame (`state.base_position`). Same axes, and the
# observation's origin is 0.70 m higher (checked in 12 scenes of M and D, `drot` 0 and `dpos` (0, 0, 0.7) in every one; AFFO-66
# found it when the first K-GT plans pointed 35 cm above the gripper). Directions are unchanged; a point moves by this.
OBS_FRAME_Z_M = 0.7
EVENT_KEYS = ("kind", "contact", "approach", "closing", "motion", "turn", "event_step", "rel", "gripper")


def table_arrays(label: Mapping) -> dict:
    """The arrays of one plan-table npz from a category label (`category_event.npz` / `category_labels/episode_*.npz`)."""
    missing = [k for k in EVENT_KEYS if k not in label]
    if missing:
        raise KeyError(f"a category label needs {EVENT_KEYS}; missing {missing}")
    kind = str(label["kind"])
    if kind not in KINDS:
        raise ValueError(f"unknown event kind {kind!r}; expected one of {KINDS}")
    rel = np.asarray(label["rel"], dtype=float)
    event = PlanEvent(kind, *(np.asarray(label[k], dtype=float) for k in ("contact", "approach", "closing", "motion", "turn")))
    event = PlanEvent(event.kind, event.contact - np.array([0.0, 0.0, OBS_FRAME_Z_M]), event.approach, event.closing,
                      event.motion, event.turn)
    # the closing line has one sign convention in every plan the policy sees: the largest component positive (rc365_plan);
    # S4-1's label uses "first component positive", which differs for lines nearly orthogonal to the first axis (4-9 %)
    event = PlanEvent(event.kind, event.contact, event.approach, canonical_line(event.closing), event.motion, event.turn)
    step = int(label["event_step"])
    if not 0 <= step < len(rel):
        raise ValueError(f"event_step {step} is outside the episode of {len(rel)} steps")
    return {"plans": episode_plans(event, step, rel), "rel": rel, "gripper": np.asarray(label["gripper"], dtype=float),
            "event_step": step, "kind": kind, "contact": event.contact, "approach": event.approach,
            "closing": event.closing, "motion": event.motion, "turn": event.turn}


def write_row(label_path: Path, target: Path) -> dict:
    """Read a label npz, write the table row npz at `target`; returns the row's event arrays (not the per-step ones)."""
    with np.load(label_path) as data:
        arrays = table_arrays({k: data[k] for k in EVENT_KEYS})
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **arrays)
    return {k: arrays[k] for k in EVENT_KEYS[:7]}
