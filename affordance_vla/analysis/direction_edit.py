"""Direction edits of the plan the policy is given in the closed loop (AFFO-83, S6-2). numpy only.

The plan's `approach` (slice 6:9) and `closing` (9:12) say HOW the gripper meets the handle; every other slice (the reach
vectors, `motion`, `turn`, `kind`) is left as it is. Two edits, applied to the vector just before it reaches the policy:

  wrong  both fields turned by `angle_deg` (90) about the WORLD vertical axis. The plan is in the observation's base frame, so
         the turn is `R_b^T Rz(angle) R_b` with `R_b` the base rotation (base-to-world) of that observation; `approach` stays a
         unit vector, `closing` an undirected line (sign fixed by `canonical_line`, as every closing line of the plan).
  none   both fields replaced by zeros: what the S3-1 `keep` switch does to a slice it does not keep (`keep_mask`) and what
         the plan holds when a field is "not given" (`field_edits.MIN_FIELD_NORM`).

A field that is already zero (after the event the plan is all zeros) stays zero, so a no-plan vector is never changed.
`unchanged_outside` is the check the tests and the evaluation log use: only the two fields differ.
"""
from __future__ import annotations

import numpy as np

from affordance_vla.analysis.field_edits import MIN_FIELD_NORM, VERTICAL, rotation
from affordance_vla.plan.rc365_plan import SLICES, canonical_line, unit

EDITS = ("wrong", "none")
FIELDS = ("approach", "closing")
WRONG_DEG = 90.0


def edit_plan(plan: np.ndarray, edit: str, base_rot: np.ndarray, angle_deg: float = WRONG_DEG) -> np.ndarray:
    """A copy of `plan` (PLAN_DIM,) with `approach` and `closing` edited; `base_rot` (3, 3) is the base-to-world rotation."""
    if edit not in EDITS:
        raise ValueError(f"edit must be one of {EDITS}, got {edit!r}")
    out = np.array(plan, dtype=np.float32, copy=True)
    turn = np.asarray(base_rot, dtype=float).T @ rotation(VERTICAL, np.deg2rad(angle_deg)) @ np.asarray(base_rot, dtype=float)
    for field in FIELDS:
        slot = SLICES[field]
        value = np.asarray(plan[slot], dtype=float)
        if np.linalg.norm(value) < MIN_FIELD_NORM:  # not given: nothing to turn or to remove
            continue
        out[slot] = 0.0 if edit == "none" else (canonical_line(turn @ value) if field == "closing" else unit(turn @ value))
    return out


def unchanged_outside(before: np.ndarray, after: np.ndarray) -> bool:
    """True when `before` and `after` agree everywhere except the slices of `FIELDS`."""
    mask = np.ones(len(before), dtype=bool)
    for field in FIELDS:
        mask[SLICES[field]] = False
    return bool(np.array_equal(np.asarray(before)[mask], np.asarray(after)[mask]))


def turned_deg(before: np.ndarray, after: np.ndarray, field: str) -> float | None:
    """Angle (degrees) between the field before and after; for `closing` the angle between the two lines (0-90)."""
    a, b = np.asarray(before[SLICES[field]], dtype=float), np.asarray(after[SLICES[field]], dtype=float)
    if np.linalg.norm(a) < MIN_FIELD_NORM or np.linalg.norm(b) < MIN_FIELD_NORM:
        return None
    cos = float(np.clip(unit(a) @ unit(b), -1.0, 1.0))
    return float(np.rad2deg(np.arccos(abs(cos) if field == "closing" else cos)))
