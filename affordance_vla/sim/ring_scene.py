"""One saved OpenDrawer scene -> its table row and its record (AFFO-45; CPU).

`scene_result(env, episode, cfg)` takes an environment that has just been reset to the episode's first state and
returns a flat `row` (handle model and dimensions, where the drawer sits, and for every candidate of the config the
smallest clearance along the travel and where, the feasible progress intervals, what blocks) and the `record` (g1 and
the configured g2; None when the handle is not a closed-loop bar), plus every candidate's `Feasibility`.
"""

from __future__ import annotations

import re
from dataclasses import asdict

import numpy as np

from affordance_vla.memory.record import Record
from affordance_vla.sim import ring_truth as rt
from affordance_vla.sim.ring_proxy import ProxyBuilder

CM = 100.0


def _interval_text(intervals: list[list[float]]) -> str:
    return ";".join(f"{a:.2f}-{b:.2f}" for a, b in intervals) if intervals else "none"


def drawer_place(env, drawer: str) -> dict:
    """Where the drawer sits: its stack (a column of drawers and doors), its index in it and the stack's size."""
    found = re.match(r"(.*)_(\d+)$", drawer)
    stack, index = (found.group(1), int(found.group(2))) if found else (drawer, 0)
    size = sum(1 for name in env.fixtures if name.startswith(stack + "_") and re.search(r"_\d+$", name))
    return {"stack": stack, "index_in_stack": index, "stack_size": size}


def candidate_columns(name: str, feas) -> dict:
    s = feas.static
    return {
        f"{name}_min_cm": round(feas.min_clearance * CM, 2),
        f"{name}_min_at": round(feas.min_at_progress, 3),
        f"{name}_min_part": feas.min_part,
        f"{name}_blocker": feas.min_blocker,
        f"{name}_feasible": _interval_text(feas.feasible),
        f"{name}_complete": feas.complete,
        f"{name}_first_blocked": "" if feas.first_blocked is None else round(feas.first_blocked, 3),
        f"{name}_pre_grasp_cm": round(feas.clearance_open_q0 * CM, 2),
        f"{name}_static_min_cm": round(s["min_clearance"] * CM, 2),
        f"{name}_static_min_at": round(s["min_at_progress"], 3),
        f"{name}_static_blocker": s["min_blocker"],
        f"{name}_static_complete": s["complete"],
        f"{name}_static_first_blocked": "" if s["first_blocked"] is None else round(s["first_blocked"], 3),
    }


def scene_result(env, episode: int, cfg: dict, meta_extra: dict | None = None) -> dict:
    """{"row": flat dict, "record": Record | None, "feasibility": {candidate: Feasibility}, "grasps": {...}}"""
    part = rt.read_part(env)
    shape = rt.handle_shape(part)
    proxies = ProxyBuilder(env)
    ep_meta = env.get_ep_meta()
    lo, hi = part.q_range
    row = {
        "episode": episode,
        "lang": ep_meta.get("lang", ""),
        "layout_id": ep_meta.get("layout_id"),
        "style_id": ep_meta.get("style_id"),
        "drawer": part.drawer,
        **drawer_place(env, part.drawer),
        "handle_model": part.model_name,
        "handle_world_z_m": round(float(part.pos[2]), 3),
        "q_range_lo": round(lo, 3),
        "q_start": round(part.q, 5),
        "q_target": round(rt.q_for_progress(env, part, cfg["travel"]["target_progress"]), 4),
        "is_loop": shape.is_ring,
        "reason": shape.reason,
        "handle_length_cm": round(shape.bar_length * CM, 1),
        "bar_width_cm": round(shape.bar_width * CM, 1),
        "bar_thickness_cm": round(shape.bar_thickness_out * CM, 1),
        "loop_depth_cm": round(shape.gap * CM, 1),
        "post_spacing_cm": round(shape.post_spacing * CM, 1),
        "middle_open": shape.middle_open,
    }
    out = {"row": row, "record": None, "feasibility": {}, "grasps": {}, "part": part, "shape": shape}
    if not shape.is_ring:
        return out
    meta = {"episode": episode, "task": cfg["task"], "split": cfg["split"], "config": cfg["name"], "seed": cfg["seed"]}
    meta.update(meta_extra or {})
    record, _, _, extra = rt.build_record(env, cfg, proxies, meta)
    out.update(record=record, feasibility=extra["feasibility"], grasps=extra["grasps"])
    row["door_state_at_q_target"] = round(rt.door_state_at(env, part, record.motion.q_target), 4)
    q_success = rt.q_for_progress(env, part, cfg["travel"]["success_threshold"])
    row["door_state_success_q"] = round(rt.door_state_at(env, part, q_success), 4)
    for name, feas in extra["feasibility"].items():
        row.update(candidate_columns(name, feas))
    for name, why in extra["refused"].items():
        row[f"{name}_refused"] = why
    return out


def record_dict(record: Record | None) -> dict | None:
    return None if record is None else asdict(record)


def finite(x) -> bool:
    return bool(np.isfinite(x))
