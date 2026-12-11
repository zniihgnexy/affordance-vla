"""Category-level paired counterfactuals of the RoboCasa365 demonstrations: another grasp on the same handle
(AFFO-63, S4-1; CPU).

Per source demonstration (human, pretrain) and variant, the grasp is changed rigidly in the object frame
(`category_cf`), the gripper path is retargeted object-centrically (MimicGen style: the segment before the contact
moves with the grasp, the segment after it rides with the object) and executed closed loop (`rc365_cf.execute`).
Success is the environment's own `_check_success()`; only successes are kept.

- mug (`CoffeeSetupMug`), two families: `azimuth_deg`, another azimuth on the ring: the grasp turned by `deg` degrees
  about the mug's vertical axis through the centre of its bounding box (a handle grasp lands on the mug's wall, which
  the gripper cannot span: most of these fail, and the success rate says so); `shift_m`, another place on the handle:
  the grasp moved by `metres` along the mug's vertical axis (the handle's bar);
- drawer (`OpenDrawer`): another place on the handle: the grasp moved by `metres` along the handle's long axis, inside
  the handle (1.5 cm margin).

The instruction is changed (a clause naming the new grasp) when the side / part of the handle of the new grasp differs
from the demonstrated one, unchanged otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from affordance_vla.affordance import category_cf as cf
from affordance_vla.sim import rc365_category_data as data
from affordance_vla.sim import rc365_cf as sim
from affordance_vla.sim import robocasa365 as rc

HANDLE_MARGIN_M = 0.015
VARIANTS = {
    "CoffeeSetupMug": [("azimuth_deg", v) for v in cf.AZIMUTH_DEG] + [("shift_m", v) for v in cf.SHIFT_M],
    "OpenDrawer": [("slide_m", v) for v in cf.SLIDE_M],
}


@dataclass
class Source:
    task: str
    episode_id: int
    episode: dict
    event: dict
    body: int
    eef: np.ndarray
    obj: np.ndarray
    ev: int
    close: int
    release: int | None
    grasp: np.ndarray  # demonstrated grasp, object frame, at the closing step


@dataclass
class NewGrasp:
    pose: np.ndarray  # object frame
    side: str
    source_side: str
    info: dict


def load_source(env, ds, task: str, ep: int, event: dict) -> Source:
    episode = rc.load_episode(ds, ep)
    rc.reset_to_episode(env, episode)
    body = sim.event_body(env, event)
    eef, obj = sim.source_poses(env, episode, body)
    ev = int(event["step"])
    close = sim.closing_step(episode["actions"], ev)
    release = sim.opening_step(episode["actions"], close)
    return Source(task, ep, episode, event, body, eef, obj, ev, close, release, cf.grasp_in_object(eef, obj, close))


def _base_dir(env, vec_world: np.ndarray) -> np.ndarray:
    return sim.base_pose(env)[:3, :3].T @ vec_world


def mug_side(env, src: Source, grasp_obj: np.ndarray, centre_obj: np.ndarray) -> str:
    """Side of the mug the grasp is on, seen from the robot (state of the closing step): near, far, left, right."""
    rc.set_state(env, src.episode["states"][src.close])
    obj = sim.body_pose(env, src.body)
    d = _base_dir(env, (obj @ grasp_obj)[:3, 3] - (obj @ np.append(centre_obj, 1.0))[:3])
    if abs(d[0]) >= abs(d[1]):
        return "near" if d[0] < 0 else "far"
    return "left" if d[1] > 0 else "right"


def mug_grasp(env, src: Source, deg: float) -> NewGrasp:
    rc.set_state(env, src.episode["states"][src.close])
    geom = data.object_geometry(env, src.event["object"])
    pts = geom.surface.points
    centre = (pts.min(0) + pts.max(0)) / 2
    pose = cf.rotate_about_axis(src.grasp, geom.up, centre, np.radians(deg))
    return NewGrasp(
        pose,
        mug_side(env, src, pose, centre),
        mug_side(env, src, src.grasp, centre),
        {"azimuth_deg": deg, "centre_body": centre.tolist(), "axis_body": np.asarray(geom.up).tolist()},
    )


def handle_axis(points: np.ndarray) -> np.ndarray:
    """Long axis of a handle's surface (unit, sign: positive along the world-upper / left end after `end_label`)."""
    c = points - points.mean(0)
    axis = np.linalg.svd(c, full_matrices=False)[2][0]
    return axis / np.linalg.norm(axis)


def end_label(env, src: Source, axis: np.ndarray, s: float, lo: float, hi: float) -> str:
    """Name of the part of the handle at position `s` along `axis`: left / right (bar across the base frame's y),
    upper / lower (bar along z), middle for the central third."""
    if abs(s - (lo + hi) / 2) < (hi - lo) / 6:
        return "middle"
    rc.set_state(env, src.episode["states"][src.close])
    a = _base_dir(env, sim.body_pose(env, src.body)[:3, :3] @ axis)
    sign = 1.0 if s > (lo + hi) / 2 else -1.0
    if abs(a[2]) > abs(a[1]):
        return "upper" if sign * a[2] > 0 else "lower"
    return "left" if sign * a[1] > 0 else "right"


def drawer_grasp(env, src: Source, metres: float) -> NewGrasp | None:
    rc.set_state(env, src.episode["states"][src.close])
    pts = data.part_geometry(env, src.body).surface.points
    axis = handle_axis(pts)
    proj = pts @ axis
    lo, hi = float(proj.min()), float(proj.max())
    s0 = float(src.grasp[:3, 3] @ axis)
    s1 = s0 + metres
    if not (lo + HANDLE_MARGIN_M <= s1 <= hi - HANDLE_MARGIN_M):
        return None
    pose = cf.slide_along_axis(src.grasp, axis, metres)
    return NewGrasp(
        pose,
        end_label(env, src, axis, s1, lo, hi),
        end_label(env, src, axis, s0, lo, hi),
        {"slide_m": metres, "axis_body": axis.tolist(), "handle_range_m": [lo, hi], "source_position_m": s0},
    )


def handle_shift_grasp(env, src: Source, metres: float) -> NewGrasp:
    """The grasp moved along the mug's vertical axis: the upper (+) or lower (-) part of the handle."""
    rc.set_state(env, src.episode["states"][src.close])
    up = np.asarray(data.object_geometry(env, src.event["object"]).up)
    side = "middle" if abs(metres) < 0.02 else ("upper" if metres > 0 else "lower")
    return NewGrasp(cf.slide_along_axis(src.grasp, up, metres), side, "middle", {"shift_m": metres})


def new_grasp(env, src: Source, family: str, value: float) -> NewGrasp | None:
    if family == "azimuth_deg":
        return mug_grasp(env, src, value)
    if family == "shift_m":
        return handle_shift_grasp(env, src, value)
    return drawer_grasp(env, src, value)


def instruction(task: str, lang: str, new: NewGrasp) -> tuple[str, bool]:
    """(instruction, changed). Changed when the named side / part of the grasp differs from the demonstrated one."""
    if new.side == new.source_side:
        return lang, False
    if task == "CoffeeSetupMug":
        if "shift_m" in new.info:
            return f"{lang} Hold the mug by the {new.side} part of its handle.", True
        return f"{lang} Hold the mug on its {new.side} side.", True
    where = "the middle" if new.side == "middle" else f"the {new.side} end"
    return f"{lang} Pull it by {where} of the handle.", True


def run_variant(env, src: Source, family: str, value: float) -> tuple[NewGrasp | None, sim.Rollout | None]:
    new = new_grasp(env, src, family, value)
    if new is None:
        return None, None
    targets = cf.retarget(src.eef, src.obj, src.close, new.pose, release=src.release)
    return new, sim.execute(env, src.episode, targets, src.close)
