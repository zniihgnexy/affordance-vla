"""Candidate grasps on a closed-loop bar handle, from definitions in a YAML file (AFFO-45; numpy only).

A definition names a position on the bar, the closing line and the approach direction by the handle's own axes
(`ring_handle.HandleShape`: `out` = the opening direction, `bar`, `wid`), so the same definition fits every handle:

    g1:
      kind: bar_mid
      at: middle                  # middle | post_pos | post_neg (just inside the post at the + or - end of the loop)
      closing: wid                # the closing line: wid | out
      approach: {axis: out, sign: -1}     # sign: +1 | -1 | down (the sign that points down in the world)

`post_*` puts the grasp `post_margin_m` inside the post. The point p is where the middle of the two pads touches the
bar; the grasp frame's origin (the fingertips' middle, see `ring_proxy`) is `pad_offset_m` ahead of it along the
approach direction. The closing line is perpendicular to the approach direction, as a pinch needs.
"""

from __future__ import annotations

import numpy as np

from affordance_vla.memory.record import Grasp, unit
from affordance_vla.sim.ring_handle import HandleShape

PAD_HALF_M = (0.008, 0.008)  # the pad boxes' half sizes across the closing line: along y and along the approach
DEFAULT_PAD_OFFSET_M = 0.015  # the pads' middle lies this far behind the fingertips' middle (from the model)


class GraspNotPossible(ValueError):
    """The candidate cannot be built on this handle (the bar is wider than the gripper opens, ...)."""


def _axis(shape: HandleShape, name: str) -> np.ndarray:
    if name not in ("out", "bar", "wid"):
        raise ValueError(f"axis must be out, bar or wid, got {name!r}")
    return np.asarray(getattr(shape, name), dtype=float)


def _sign(spec, axis: np.ndarray, down: np.ndarray) -> float:
    if spec == "down":
        return 1.0 if float(axis @ down) >= 0 else -1.0
    if spec in (1, -1, 1.0, -1.0):
        return float(spec)
    raise ValueError(f"sign must be +1, -1 or 'down', got {spec!r}")


def grasp_frame(closing: np.ndarray, approach: np.ndarray) -> np.ndarray:
    """Rotation whose columns are the closing line, y and the approach direction (right-handed)."""
    z = unit(approach)
    x = unit(closing - (closing @ z) * z)
    return np.stack([x, np.cross(z, x), z], axis=1)


def build_grasp(
    grasp_id: str,
    spec: dict,
    shape: HandleShape,
    down_in_part: np.ndarray,
    gap_range: tuple[float, float],
    open_margin_m: float,
    post_margin_m: float,
    pad_offset_m: float = DEFAULT_PAD_OFFSET_M,
) -> Grasp:
    if not shape.is_ring:
        raise GraspNotPossible(f"not a closed-loop bar: {shape.reason}")
    bar, centre = _axis(shape, "bar"), np.asarray(shape.bar_centre, dtype=float)
    at = spec.get("at", "middle")
    l_mid = float(centre @ bar)
    if at == "middle":
        l_target = l_mid
    elif at in ("post_pos", "post_neg"):
        half = shape.post_spacing / 2
        l_target = shape.window_centre + (half - post_margin_m if at == "post_pos" else -half + post_margin_m)
    else:
        raise ValueError(f"at must be middle, post_pos or post_neg, got {at!r}")
    point = centre + (l_target - l_mid) * bar
    closing = _axis(shape, spec["closing"])
    approach_axis = _axis(shape, spec["approach"]["axis"])
    approach = approach_axis * _sign(spec["approach"]["sign"], approach_axis, down_in_part)
    hold = {"wid": shape.bar_width, "out": shape.bar_thickness_out}.get(spec["closing"])
    if hold is None:
        raise ValueError("the closing line must be wid or out (a pinch across the bar)")
    if hold > gap_range[1]:
        raise GraspNotPossible(f"the bar is {hold * 100:.1f} cm across, the gripper opens {gap_range[1] * 100:.1f} cm")
    width = float(min(hold + 2 * open_margin_m, gap_range[1]))
    rot = grasp_frame(closing, approach)
    origin = point + pad_offset_m * rot[:, 2]
    ell = rot[:, 0]
    patch = {
        "source": "geometry",  # predicted from the bar's shape; the planner's contact check fills `measured`
        "centres": [(point + s * hold / 2 * ell).tolist() for s in (1.0, -1.0)],
        "half_extent": list(PAD_HALF_M),
        "measured": None,
    }
    return Grasp(
        id=grasp_id,
        kind=spec["kind"],
        point=point,
        approach=rot[:, 2],
        closing=ell,
        width=width,
        hold_width=float(hold),
        target_pose={"pos": origin.tolist(), "rot": rot.tolist(), "frame": "part"},
        contact_patch=patch,
    )
