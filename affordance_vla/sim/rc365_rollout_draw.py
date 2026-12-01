"""The plan a recorded rollout was given, as things to draw in the world: where it pointed (the true contact in green,
the moved one in red, a grey line between them), and what it said about the touch (approach, closing line, motion,
turn).

The plan vector of AFFO-20 (`affordance_vla/plan/rc365_plan.py`, 21 numbers in the robot base frame) is turned into
world vectors with the base's rotation at the rendered step. `PLAN_SLICES` repeats that layout so that the Mac needs
nothing of the training side; keep it equal to `rc365_plan.SLICES`."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from affordance_vla.sim.live_view import Line, Marker

PLAN_SLICES = {"reach_far": slice(0, 3), "reach_near": slice(3, 6), "approach": slice(6, 9), "closing": slice(9, 12),
               "motion": slice(12, 15), "turn": slice(15, 18), "kind": slice(18, 21)}
BASE_BODY = "mobilebase0_base"  # the frame the plan is written in (obs `robot0_base_pos` / `robot0_base_quat`)
GREEN, RED, GREY = (0.1, 0.7, 0.3, 0.95), (0.9, 0.1, 0.1, 0.95), (0.5, 0.5, 0.5, 0.8)
ORANGE, BLUE = (0.95, 0.5, 0.1, 0.95), (0.2, 0.45, 0.95, 0.9)
MOTION, PURPLE = (0.1, 0.75, 0.3, 0.95), (0.6, 0.25, 0.8, 0.9)
CLOSING_HALF_M, ARROW_M = 0.06, 0.12
LEGEND = ("green dot = the plan's true contact (ORACLE) · red dot = the moved plan the policy was given · "
          "grey = the offset · orange arrow = approach · blue = closing line · green arrow = where the part moves · "
          "purple = turn axis and sign")


@dataclass(frozen=True)
class Overlay:
    """What to draw at one step; `contact` is the point the close-up camera looks at (None: no plan at this step)."""

    markers: tuple[Marker, ...] = ()
    lines: tuple[Line, ...] = ()
    contact: np.ndarray | None = None
    approach: np.ndarray | None = None  # world direction, to pick the camera side


def base_rotation(env) -> np.ndarray:
    """(3, 3) rotation of the robot base in the current state (world <- base)."""
    import mujoco

    model, data = env.sim.model._model, env.sim.data._data
    return data.xmat[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, BASE_BODY)].reshape(3, 3).copy()


def latest_query(queries: list[dict], step: int) -> dict | None:
    """The plan query the policy last made at or before `step`."""
    before = [q for q in queries if q["step"] <= step]
    return before[-1] if before else None


def true_contact(query: dict, shift_base: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """The world contact of the plan before it was moved: the given one minus the shift (a base-frame vector)."""
    return np.asarray(query["contact_world"], dtype=float) - rotation @ np.asarray(shift_base, dtype=float)


def overlay_at(queries: list[dict], step: int, shift_base: np.ndarray, rotation: np.ndarray) -> Overlay:
    """The drawing for `step`: nothing before the first plan and after the plan has ended (kind all zero)."""
    query = latest_query(queries, step)
    if query is None or not np.asarray(query["plan"])[PLAN_SLICES["kind"]].any():
        return Overlay()
    plan = np.asarray(query["plan"], dtype=float)
    given = np.asarray(query["contact_world"], dtype=float)
    moved = bool(np.any(shift_base))
    world = {name: rotation @ plan[PLAN_SLICES[name]] for name in ("approach", "closing", "motion", "turn")}
    markers = [Marker(given, RED if moved else GREEN, 0.016)]
    lines = [Line(given - CLOSING_HALF_M * world["closing"], given + CLOSING_HALF_M * world["closing"], BLUE)]
    if world["approach"].any():
        lines.append(Line(given - ARROW_M * world["approach"], given, ORANGE, arrow=True))
    if world["motion"].any():
        lines.append(Line(given, given + ARROW_M * world["motion"], MOTION, 0.007, arrow=True))
    if world["turn"].any():
        lines.append(Line(given - 0.08 * world["turn"], given + 0.08 * world["turn"], PURPLE, 0.004, arrow=True))
    if moved:
        original = true_contact(query, shift_base, rotation)
        markers.append(Marker(original, GREEN, 0.014))
        lines.append(Line(original, given, GREY, 0.003))
    return Overlay(tuple(markers), tuple(lines), given, world["approach"] if world["approach"].any() else None)
