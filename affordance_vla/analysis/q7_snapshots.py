"""Snapshot edits for the open-loop gain test (AFFO-53, Q7): which frames, which plans, which label changes. numpy only.

A snapshot is one frame of a labelled human demonstration shortly before its first contact: the same images, the same
instruction, and the demonstrated plan of that step. An *edit* gives the policy a different plan for that same frame:

  real      the contact moved to another real target of the same scene (`alternate`: another handle, knob, drawer or
            door of the fixture, or another object of a category with grasp statistics)
  control   the contact moved by the same distance in a random direction (the training counterfactual's geometry:
            `shifted_contact`, kept above the demonstration's lowest point)

Only the six reach slots of the plan change, as in AFFO-20's moved plans; the label change is AFFO-20's rewrite of the
action chunk for that contact (`moved_chunk`: the demonstrated path moved to the new contact), restricted to the
entries the loss would use (`mask`, dims 0:7: translation, rotation, gripper).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from affordance_vla.plan.rc365_plan import plan_vector
from affordance_vla.training.counterfactual import arc_lengths
from affordance_vla.training.rc365_plan_samples import EpisodePlan, moved_chunk, shifted_contact

LABEL_DIMS = 7  # translation 0:3, rotation 3:6, gripper 6; the base-motion and mode dims are constant in these tasks


def usable_steps(episode: EpisodePlan, fractions: list[float], min_remaining_m: float) -> list[int]:
    """Steps at the given fractions of the way to the event, where at least `min_remaining_m` of path is left."""
    steps = []
    for fraction in fractions:
        step = int(fraction * episode.event_step)
        path = episode.rel[step:episode.event_step + 1]
        if step < episode.event_step and len(path) >= 2 and arc_lengths(path)[-1] >= min_remaining_m:
            steps.append(step)
    return sorted(set(steps))


def control_contact(rng: np.random.Generator, contact: np.ndarray, radius: float, floor_z: float,
                    tries: int = 50) -> np.ndarray:
    """`contact` moved by exactly `radius` metres in a random direction (azimuth free, elevation within 30 degrees),
    redrawn until it stays above `floor_z`; the last draw is clipped to the floor if none does."""
    for _ in range(tries):
        moved = shifted_contact(rng, contact, -np.inf, radius)
        if moved[2] >= floor_z:
            return moved
    return shifted_contact(rng, contact, floor_z, radius)


@dataclass(frozen=True)
class Edit:
    plan: np.ndarray  # (PLAN_DIM,) the plan the policy is given
    contact: np.ndarray  # (3,) where it points (base frame)
    label_change: np.ndarray  # (H, 12) rewritten action chunk minus the demonstrated one
    mask: np.ndarray  # (H, 12) bool: the entries the label defines (dims 0:LABEL_DIMS only)
    size_m: float  # distance between the original and the new contact


def build_edit(episode: EpisodePlan, step: int, chunk: np.ndarray, new_contact: np.ndarray) -> Edit | None:
    """The edit that points the plan of `step` at `new_contact`, with its label change; None if the chunk cannot be
    rewritten (the sample is on the event or closer than AFFO-20's minimum)."""
    rewritten = moved_chunk(episode, step, chunk, np.asarray(new_contact, dtype=float))
    if rewritten is None:
        return None
    out, valid = rewritten
    mask = valid.copy()
    mask[:, LABEL_DIMS:] = False
    plan = plan_vector(episode.event.moved(new_contact), episode.rel[step])
    return Edit(plan, np.asarray(new_contact, dtype=float), (out - np.asarray(chunk, dtype=np.float32)), mask,
                float(np.linalg.norm(np.asarray(new_contact) - episode.event.contact)))


def pick_alternate(true_contact: np.ndarray, candidates: list[dict], low_m: float, high_m: float) -> dict | None:
    """The valid candidate nearest to the true contact whose distance is within [low_m, high_m]; each candidate has
    `contact` (3,) and the flags `visible` and `inside` (in a camera's frame, inside the demonstrated workspace)."""
    best = None
    for candidate in candidates:
        gap = float(np.linalg.norm(np.asarray(candidate["contact"]) - np.asarray(true_contact)))
        if low_m <= gap <= high_m and candidate["visible"] and candidate["inside"] and (best is None or gap < best[0]):
            best = (gap, candidate)
    return None if best is None else {**best[1], "distance_m": best[0]}


def workspace_box(rel_paths: list[np.ndarray], margin_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Box (lo, hi) of the gripper positions of the demonstrations (1st to 99th percentile) widened by the margin."""
    every = np.concatenate(rel_paths, axis=0)
    return np.percentile(every, 1, axis=0) - margin_m, np.percentile(every, 99, axis=0) + margin_m
