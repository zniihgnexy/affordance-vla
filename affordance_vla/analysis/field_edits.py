"""Single-field plan edits and what they should do to the action chunk (AFFO-59, S3-1). numpy only.

A snapshot is one frame of a labelled human demonstration a few steps before its first contact (event step `e`): the
same images, instruction and demonstrated plan. An *edit* changes ONE field of the 21-number plan (`approach`,
`closing` or `motion`; every other number, the reach slots included, stays as demonstrated) and the *expected change*
of the action chunk is defined here, before any number exists (see `configs/rc365/s3_1/edits.yaml`). Chunk entry `k`
is the action taken at episode step `s + k` (`s` the snapshot step); entries with `s + k < e` lead to the event,
entries with `s + k >= e` come after it. Actions are in the normalised label space of the training loader, in which a
translation action is the raw one and a rotation action is a base-frame axis-angle increment (`rot_scale_rad` radians
per unit, measured on the target demonstrations).

  approach  the unit direction `a` the gripper moved over the 10 steps before the event. Edit: `a` -> `a'` (turned by
            `angle_deg` about the vertical axis, either sign). Expected: the translation actions of the entries in
            that window (`e - 10 <= s + k < e`) turn by the same rotation: `R act_k - act_k`; nothing else changes.
  closing   the closing line `c` of the fingers at the event. Edit: `c` -> `c'` (turned by `angle_deg` about the
            approach direction `a`). Expected: the wrist turns by that angle about `a` before the event: the
            rotation actions of the `n` entries that lead to the event each gain `angle * a / (rot_scale_rad * n)`.
  motion    the unit direction `m` the part moves along at the contact (part tasks only). Edit: `m` -> `m'` (as for
            `approach`). Expected: the translation actions of the entries after the event turn by the same rotation.

The control of an edit changes the same field by the same angle about a random axis perpendicular to it, and its
expected change is defined the same way. An edit that cannot be defined on a snapshot (too few entries in its window,
the field is zero or parallel to its axis; for `approach` and `motion` also: the demonstrated translation of the
window does not itself point along the field, cosine below `min_demo_alignment`) is `valid = False` and is left out
of every table.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from affordance_vla.plan.rc365_plan import SLICES, canonical_line, unit

FIELDS = ("approach", "closing", "motion")
VERTICAL = np.array([0.0, 0.0, 1.0])
MIN_FIELD_NORM = 0.5  # a plan field shorter than this is "not given" (zeros) and cannot be edited
TRIES = 50


@dataclass(frozen=True)
class FieldEdit:
    valid: bool
    plan: np.ndarray  # (PLAN_DIM,) the plan the policy is given
    label_change: np.ndarray  # (H, 12) the expected change of the chunk
    mask: np.ndarray  # (H, 12) bool: the entries the expectation defines
    size_rad: float  # the angle by which the field is changed


def rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """(3, 3) rotation by `angle` radians about `axis` (Rodrigues)."""
    axis = unit(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * (k @ k)


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.arccos(np.clip(unit(a) @ unit(b), -1.0, 1.0)))


def perpendicular_axis(rng: np.random.Generator, vector: np.ndarray) -> np.ndarray:
    """A random unit vector perpendicular to `vector`."""
    random = unit(rng.normal(size=3))
    return unit(random - (random @ unit(vector)) * unit(vector))


def _invalid(shape: tuple[int, int], plan: np.ndarray) -> FieldEdit:
    return FieldEdit(False, plan, np.zeros(shape, np.float32), np.zeros(shape, bool), 0.0)


def window(field: str, step: int, event_step: int, horizon: int, approach_steps: int) -> np.ndarray:
    """Boolean (H,) of the chunk entries the expectation of `field` defines."""
    k = step + np.arange(horizon)
    if field == "approach":
        return (k >= event_step - approach_steps) & (k < event_step)
    if field == "closing":
        return k < event_step
    return k >= event_step


def _expected(field: str, chunk: np.ndarray, rows: np.ndarray, turn: np.ndarray, axis: np.ndarray, angle: float,
              rot_scale: float) -> tuple[np.ndarray, np.ndarray]:
    """(label change, mask) of an edit that turns the field by `angle` about `axis`; `turn` is the rotation matrix of a
    translation-valued field, the wrist rotation about `axis` for the closing line."""
    change, mask = np.zeros(chunk.shape, np.float32), np.zeros(chunk.shape, bool)
    if field == "closing":
        change[rows, 3:6] = unit(axis) * angle / (rot_scale * rows.sum())
        mask[rows, 3:6] = True
    else:
        change[rows, 0:3] = chunk[rows, 0:3] @ turn.T - chunk[rows, 0:3]
        mask[rows, 0:3] = True
    return change, mask


def field_edits(plan_demo: np.ndarray, chunk: np.ndarray, step: int, event_step: int, field: str,
                rng: np.random.Generator, cfg: dict) -> list[FieldEdit]:
    """[real, control 0, control 1, ...] edits of `field` on one snapshot (`cfg`: the `edits` section of the config)."""
    if field not in FIELDS:
        raise ValueError(f"field must be one of {FIELDS}, got {field!r}")
    horizon, angle = len(chunk), np.deg2rad(cfg["angle_deg"][field])
    rows = window(field, step, event_step, horizon, cfg["approach_steps"])
    slot = SLICES[field]
    value, approach = np.asarray(plan_demo[slot], dtype=float), np.asarray(plan_demo[SLICES["approach"]], dtype=float)
    minimum = {"approach": cfg["min_window_steps"], "closing": cfg["min_pre_steps"], "motion": cfg["min_post_steps"]}
    bad = (rows.sum() < minimum[field] or np.linalg.norm(value) < MIN_FIELD_NORM
           or (field == "closing" and np.linalg.norm(approach) < MIN_FIELD_NORM))
    if not bad and field != "closing":  # the demonstration itself must move the way the field says
        bad = unit(chunk[rows, :3].sum(axis=0)) @ unit(value) < cfg["min_demo_alignment"]
    if bad:
        return [_invalid(chunk.shape, plan_demo)] * (1 + cfg["controls"])
    axis = approach if field == "closing" else VERTICAL
    if field != "closing" and abs(unit(value) @ VERTICAL) > cfg["max_vertical"]:  # ~parallel to the axis
        return [_invalid(chunk.shape, plan_demo)] * (1 + cfg["controls"])
    if field == "closing" and np.sin(angle_between(value, approach)) < cfg["min_sin"]:
        return [_invalid(chunk.shape, plan_demo)] * (1 + cfg["controls"])
    sign = rng.choice([-1.0, 1.0])
    turn = rotation(axis, sign * angle)
    new = turn @ value
    size = angle_between(value, new) if field != "closing" else float(np.arccos(min(1.0, abs(unit(value) @ unit(new)))))
    edits = [(turn, axis, sign * angle, new)]
    for _ in range(cfg["controls"]):
        about = perpendicular_axis(rng, value)
        sense = rng.choice([-1.0, 1.0])
        spun = rotation(about, sense * size)
        edits.append((spun, about, sense * size, spun @ value))
    out = []
    for matrix, about, turned, vector in edits:
        plan = np.array(plan_demo, dtype=np.float32, copy=True)
        plan[slot] = canonical_line(vector) if field == "closing" else unit(vector)
        change, mask = _expected(field, chunk, rows, matrix, about, turned, cfg["rot_scale_rad"])
        out.append(FieldEdit(True, plan, change, mask, size))
    return out
