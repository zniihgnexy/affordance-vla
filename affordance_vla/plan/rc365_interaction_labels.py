"""Action types, groups and target-frame labels of the stored interaction events (AFFO-32).

The action type of an event is its part ('drawer', 'door', 'knob', 'faucet') or the grasp of a mug at the handle
('mug_handle') or body ('mug_body') or of another object ('other_object'). A mug grasp is a handle grasp when its
centre is within `HANDLE_ZONE_DEG` of the handle's azimuth in the handle-aligned category frame (the rule of the
ring treatment, rc365_symmetry.py). The group an event belongs to for "a different kitchen or instance": its kitchen
(layout and style) for every event, its mug instance for a grasp.

The target-frame labels compared by the nearest-neighbour checks: the closing line and the post-contact motion
direction, in the part body's frame (a part) or the handle-aligned category frame (a mug). A cup or a bowl has no
handle that fixes its azimuth, so it has no such labels. Only numpy is used.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from affordance_vla.plan import rc365_events as ev
from affordance_vla.plan import rc365_interaction_features as feat
from affordance_vla.plan import rc365_symmetry as sym
from affordance_vla.plan.rc365_interaction_io import Event, action_type


@dataclass(frozen=True)
class EventLabels:
    name: str
    split: str
    kitchen: str
    instance: str | None
    kind: str
    action: str
    closing: np.ndarray | None  # (3,) unit, in the target frame (a line: the sign is free)
    motion: np.ndarray | None  # (3,) unit, in the target frame; None when the gripper hardly moves


def mug_items(extract_folder: Path) -> dict[str, sym.Item]:
    """Handle-aligned item (surface, category frame, grasps) of every mug instance of the AFFO-15 extraction."""
    folder = Path(extract_folder)
    grasps = [g for g in ev.object_grasps(ev.load_results(folder)) if g.category == "mug"]
    surfaces = {g.instance: ev.load_surface(folder, g.instance) for g in grasps}
    return {item.name: item for item in sym.build_items(grasps, surfaces)}


def is_handle_grasp(item: sym.Item, centre: np.ndarray) -> bool:
    return abs(np.degrees(sym.azimuth(item.frame, centre)[0])) <= sym.HANDLE_ZONE_DEG


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def label_event(
    event: Event,
    arrays: dict,
    items: dict[str, sym.Item],
    groups: dict[str, str] | None = None,
    object_frame: bool = False,
) -> EventLabels:
    """`groups` names the action type of a non-mug object (see `action_type`); with `object_frame` its closing line
    and motion are given in the object's body frame instead of being unset (AFFO-36). Off: the AFFO-32 labels."""
    meta = event.meta
    i = feat.track_index(arrays, meta, 0)
    rot_world = arrays["track_rot"][i]
    body = arrays["track_target_rot"][i]
    move = feat.displacement(arrays, meta, 0, feat.MOTION_WINDOW, 0)
    move_world = None if move is None else rot_world @ move
    long_enough = move_world is not None and np.linalg.norm(move_world) >= feat.MIN_MOTION_M
    closing, motion = body.T @ rot_world[:, 0], (body.T @ move_world if long_enough else None)
    handle = None
    if meta["kind"] == "object" and meta["category"] == "mug":
        item = items[meta["instance"]]
        centre = body.T @ (arrays["track_centre"][i] - arrays["track_target_pos"][i])
        handle = is_handle_grasp(item, centre)
        closing = item.frame.axis_to_category(closing)
        motion = item.frame.axis_to_category(motion) if long_enough else None
    elif meta["kind"] == "object" and not object_frame:
        closing = motion = None  # no handle fixes the azimuth of a cup or a bowl
    return EventLabels(
        event.name,
        meta["split"],
        meta["kitchen"],
        meta.get("instance"),
        meta["kind"],
        action_type(meta, handle, groups),
        None if closing is None else _unit(closing),
        None if motion is None else _unit(motion),
    )
