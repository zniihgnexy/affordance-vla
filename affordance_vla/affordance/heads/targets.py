"""Training targets of the map heads from one stored label frame (numpy only).

A label frame is what S1-1 writes: a `ViewMap` per camera (pixel resolution, with the 3D layers and the contact-depth
layer) and the list of its targets (`targets.json`: the demonstrated one, `source` "demo" and the instruction's, and the
instances painted from templates). The heads work on cells, so every layer is brought to a grid of `patch` x `patch`
pixel cells (`patchify`, with the sub-cell offset). Supervision rules (AFFO-51, option 4A):

- the demonstrated target supervises every field (score, direction, approach, contact depth, offset);
- a template instance supervises the score and the contact position (offset, contact depth) only: its direction and
  approach are placeholders (`field_ok` is False in the cells it owns);
- a template faucet is left out entirely: the cells of its heat are `valid` = False (no loss, no metric);
- instances without a template are `IGNORE` in the map already (`valid` = False), never negatives.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from affordance_vla.affordance import io as aio
from affordance_vla.affordance import record as rec
from affordance_vla.affordance.labels import Target, paint_view, patchify
from affordance_vla.affordance.lift import project
from affordance_vla.affordance.schema import IGNORE, ViewMap

CAMERAS = ("robot0_agentview_left", "robot0_agentview_right")
LEFT_OUT_KIND = "faucet_handle"  # a template of this kind is a 5.9 cm guess: not even its position is a label
ZONE_SCORE = 0.01  # cells whose heat of a left-out target is above this are left out
MIN_CONTACT_Z = (
    0.30  # a target whose contact is nearer than this to a camera is not a label there (its heat covers the view)
)
OWNER_SCORE = 0.10  # the fields of a cell are supervised where the demonstrated target has at least this heat


def to_target(t: dict, sigma_m: float = 0.02) -> Target:
    """The `Target` of one `targets.json` entry (base frame)."""
    r = rec.Record.from_dict(t["record"]) if isinstance(t["record"], dict) else t["record"]
    g = r.grasps[0]
    return Target(
        int(t["inst"]),
        t["kind"],
        np.asarray(g.point, float),
        np.asarray(g.closing, float),
        np.asarray(g.approach, float),
        sigma_m,
        t["source"],
    )


def load_frame(frame_dir: Path | str) -> tuple[list[ViewMap], dict]:
    d = Path(frame_dir)
    return [aio.load_view(d / f"view_{c}.npz") for c in CAMERAS], json.loads((d / "targets.json").read_text())


def _paint(vm: ViewMap, targets: list[Target]) -> ViewMap:
    return paint_view(vm.camera, vm.depth, vm.inst, targets, True, "ray", True, True)


def _any_cell(mask: np.ndarray, patch: int) -> np.ndarray:
    h, w = mask.shape
    return mask.reshape(h // patch, patch, w // patch, patch).any(axis=(1, 3))


def frame_targets(views: list[ViewMap], info: dict, patch: int, sigma_m: float = 0.02) -> dict[str, np.ndarray]:
    """Per-cell targets of a frame on a grid of `patch`-pixel cells, views stacked on axis 0.

    score, named (heat of the demonstrated target alone: what the instruction picks), offset (2, in pixels), cdepth,
    depth (visible surface), dir3d (6), appr3d (3), valid, field_ok, inst (the map's own labelled id, -1 = IGNORE)."""
    ts = [to_target(t, sigma_m) for t in info["targets"]]
    demo = [t for t in ts if t.source == "demo"]
    left_out = [t for t in ts if t.source != "demo" and t.kind == LEFT_OUT_KIND]
    out: dict[str, list[np.ndarray]] = {}
    for vm in views:
        near = [t for t in ts if project(vm.camera, t.point)[1][0] < MIN_CONTACT_Z]
        out_here = left_out + [t for t in near if t not in left_out]
        full = patchify(vm, patch, with_offset=True)
        named = patchify(_paint(vm, demo), patch)
        zone = np.zeros(full.shape, bool)
        if out_here:
            zone = _any_cell(_paint(vm, out_here).score > ZONE_SCORE, patch)
        field_ok = (named.score > OWNER_SCORE) & (named.score >= full.score - 1e-4)
        layers = {
            "score": full.score,
            "named": named.score,
            "offset": full.offset,
            "cdepth": full.cdepth,
            "depth": full.depth,
            "dir3d": full.dir3d,
            "appr3d": full.appr3d,
            "valid": (full.inst != IGNORE) & ~zone,
            "field_ok": field_ok & ~zone,
            "inst": full.inst,
        }
        for k, v in layers.items():
            out.setdefault(k, []).append(v)
    return {k: np.stack(v) for k, v in out.items()}


def camera_arrays(views: list[ViewMap]) -> tuple[np.ndarray, np.ndarray]:
    """K (2, 3, 3) and T_base_cam (2, 4, 4) of a frame's views."""
    return (
        np.stack([np.asarray(v.camera.K, np.float32) for v in views]),
        np.stack([np.asarray(v.camera.T_base_cam, np.float32) for v in views]),
    )
