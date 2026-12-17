"""Counterfactual samples for RoboCasa365 (AFFO-20): the same picture, the plan moved, the action chunk rewritten.

A training sample is the normalised 16-step action chunk of the starVLA loader, dims
`[pos 0:3, rot 3:6, gripper 6, base motion 7:11, control mode 11]` (min-max normalisation with min -1, max 1 on dims
0:7, so a translation action is the raw one: a full-scale step moves the gripper about `MOTION_SCALE_M` in the base
frame). `moved_chunk` follows `affordance_vla.training.plan_samples.shifted_sample` (LIBERO) on these arrays: the
demonstrated path from the sample's step to the event is moved to the new contact by `counterfactual.py`, the
translation actions get the difference between walking the moved and the unmoved path, and the entries that no
longer make sense (rotation after the arrival, the gripper of a part touch) are masked out of the loss.
Only numpy is used.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from affordance_vla.plan.rc365_plan import MOTION_SCALE_M, PlanEvent
from affordance_vla.training.counterfactual import Retarget, arc_lengths, counterfactual_chunk

MIN_REMAINING_M = 0.03  # closer to the contact than this, a step is not paired with another contact
SHIFT_RANGE_M = (0.05, 0.12)  # how far the contact is moved (random direction): a few handle widths, within reach
SHIFT_ELEVATION_DEG = 30.0  # the direction is within this angle of the horizontal plane
RETARGET = Retarget(rigid_tail=0.10, scale_from_start=True)
CLOSE = 1.0  # gripper command: +1 close, -1 open


@dataclass(frozen=True)
class EpisodePlan:
    """A labelled demonstration: its plan event and the arrays the rewriting needs (base frame)."""

    event: PlanEvent
    event_step: int
    rel: np.ndarray  # (T, 3) gripper position relative to the base at each step
    gripper: np.ndarray  # (T,) gripper command: -1 open, +1 close
    plans: np.ndarray  # (T, PLAN_DIM) the demonstrated plan at each step (zeros after the event)


def close_step(gripper: np.ndarray, event_step: int) -> int | None:
    """The last step at or before the event where the gripper command turned to close; None if it never did."""
    flips = np.flatnonzero((gripper[1:] > 0) & (gripper[:-1] <= 0)) + 1
    flips = flips[flips <= event_step]
    return int(flips[-1]) if len(flips) else None


def shifted_contact(rng: np.random.Generator, contact: np.ndarray, floor_z: float,
                    radius: float | None = None) -> np.ndarray:
    """`contact` moved by `radius` (default: a random one in SHIFT_RANGE_M) metres in a random direction (azimuth
    free, elevation within a limit); the height is kept above `floor_z`."""
    radius = rng.uniform(*SHIFT_RANGE_M) if radius is None else radius
    azimuth = rng.uniform(0.0, 2.0 * np.pi)
    elevation = np.deg2rad(rng.uniform(-SHIFT_ELEVATION_DEG, SHIFT_ELEVATION_DEG))
    flat = np.cos(elevation)
    step = radius * np.array([flat * np.cos(azimuth), flat * np.sin(azimuth), np.sin(elevation)])
    moved = np.asarray(contact, dtype=float) + step
    moved[2] = max(moved[2], floor_z)
    return moved


def _flip_remaining(episode: EpisodePlan, step: int, arc: np.ndarray) -> float:
    """Distance before the contact at which the demonstration gave the close command (inf: already given)."""
    flip = close_step(episode.gripper, episode.event_step)
    if flip is None:
        return 0.0
    return float("inf") if flip <= step else float(arc[-1] - arc[flip - step])


def moved_chunk(episode: EpisodePlan, step: int, chunk: np.ndarray, new_contact: np.ndarray,
                scale: float = MOTION_SCALE_M, retarget: Retarget = RETARGET,
                min_remaining: float = MIN_REMAINING_M) -> tuple[np.ndarray, np.ndarray] | None:
    """(rewritten chunk, valid mask), both (H, 12), for the sample at `step` if the contact were at `new_contact`.

    None when the sample is not on the way to the event or less than `min_remaining` metres from it.
    An unchanged contact gives the demonstrated translation (lag compensation included).
    """
    horizon = len(chunk)
    path = episode.rel[step:episode.event_step + 1]
    if step >= episode.event_step or len(path) < 2 or arc_lengths(path)[-1] <= min_remaining:
        return None
    arc = arc_lengths(path)
    flip = _flip_remaining(episode, step, arc)
    target = counterfactual_chunk(path, new_contact, horizon, flip, max_step=scale, retarget=retarget)
    unmoved = counterfactual_chunk(path, path[-1], horizon, flip, max_step=scale, retarget=retarget)
    added = np.diff(np.vstack([np.zeros(3), target.points - unmoved.points]), axis=0) / scale
    past_event = np.arange(horizon) >= len(path) - 1
    out = np.array(chunk, dtype=np.float32, copy=True)
    out[past_event, :3] = 0.0
    out[:, :3] = np.clip(out[:, :3] + added, -1.0, 1.0)
    valid = np.ones(out.shape, dtype=bool)
    valid[:, 3:6] = (target.valid & ~past_event)[:, None]
    if episode.event.kind == "grasp":
        out[:, 6] = np.where(target.closed, CLOSE, -CLOSE)
    else:
        valid[:, 6] = False  # a part touch has no demonstrated close command to move
    return out, valid


def chunk_path(start: np.ndarray, chunk: np.ndarray, scale: float = MOTION_SCALE_M) -> np.ndarray:
    """(H + 1, 3) the gripper positions a chunk's translation asks for, from `start` (metres)."""
    return np.asarray(start, dtype=float) + np.vstack([np.zeros(3), np.cumsum(chunk[:, :3] * scale, axis=0)])
