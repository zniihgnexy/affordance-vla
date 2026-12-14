"""Category-level labels (AFFO-63, S4-1): where, how and which way to act on ANY instance of a category, read from the
demonstrations of the other instances of it.

A `CategoryModel` is built once from source instances (their surface, frame and demonstrated grasps, see
`category_map.py`). `model.target(geometry, robot, near)` gives the label of one instance in the INSTANCE body frame;
`CategoryTarget.in_base` moves it to the robot base frame, from which the existing module makes ViewMap, PointMap and
`interaction_record/v1` (source `category:<kind>`). The `demo` and `template` sources are untouched.

Two platforms (`kind`):
- `mug_handle` (mug x grasp the handle): category frame of AFFO-15 (height and body radius 1, handle along +x), the
  handle length aligned to the sources' median before the transfer (AFFO-18, `length`), ring treatment;
- `drawer_handle` (drawer x pull open): the PART frame (origin = the handle body's origin, axes = the body's), metres.

What a target says (every quantity: unit and frame in `UNITS`):
- `point`: the contact on the instance surface (the highest-scoring place, centroid of the region within
  `REGION_FRACTION` of the peak), `centre`: where the middle of the two fingertips goes (point + mean offset);
- `closing`: the closing line; `approach`: the gripper approach axis; `path`: the direction the gripper travels in the
  last steps before the contact; `motion`: where the part moves after the contact (drawer: joint axis x sign, in
  the part
  frame; none for a mug).
`near` (a demonstrated contact in the body frame) restricts the peak to within `SNAP_RADIUS_M` of it: the label of a
training demonstration is the category's version of THAT grasp, so plan and actions agree; without `near` (test time)
the peak is the global one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.spatial import cKDTree

from affordance_vla.affordance.category_map import (
    Carried,
    CategoryField,
    CategorySource,
    build_field,
    carry,
    ring_filled,
    window_by_robot,
)
from affordance_vla.affordance.labels import Target
from affordance_vla.affordance.record import Grasp, Motion, Part, Record, canonical_line, unit
from affordance_vla.plan import handle_align as align
from affordance_vla.plan.category_frame import CategoryFrame, fit_frame
from affordance_vla.sim.object_surface import Surface
from affordance_vla.sim.rc365_afford_templates import line_mean

SOURCE_PREFIX = "category:"
REGION_FRACTION = 0.8  # the contact region: points scoring at least this share of the peak ...
REGION_RADIUS_M = 0.03  # ... and within this distance of the peak point (metres)
AT_RADIUS_M = 0.03  # `at`: the label is read at the nearest scored surface point within this distance (metres)
SNAP_RADIUS_M = 0.05  # `near`: the peak is searched within this distance of the demonstrated contact (metres)
UNITS = {
    "point": "m, robot base frame",
    "centre": "m, robot base frame",
    "closing": "unit line, robot base frame (sign meaningless)",
    "approach": "unit vector, robot base frame, palm to fingertips",
    "path": "unit vector, robot base frame, gripper travel before the contact",
    "motion": "unit vector, robot base frame, part travel after the contact (0 for a grasp)",
}
KINDS = ("mug_handle", "drawer_handle")


FRAME_MODES = ("part", "centered", "centered_length")


def identity_frame() -> CategoryFrame:
    """The part frame: the surface is already in it (origin at the handle body's origin), metres."""
    return CategoryFrame(np.zeros(3), np.eye(3), np.ones(3))


def handle_length(points: np.ndarray) -> float:
    """The handle's length: its extent along the longest part-frame axis, metres."""
    return float(np.ptp(points, axis=0).max())


def handle_frame(surface: Surface, mode: str, reference: float = 0.0) -> CategoryFrame:
    """The category frame of a part (handle) from its surface in the part frame. `part`: the part frame itself;
    `centered`: the same axes with the origin at the surface centroid (a handle model's body origin can be anywhere
    on it); `centered_length`: plus the extent along the longest axis rescaled to `reference` (a longer or scaled
    handle maps onto the same coordinates). The axes never rotate, so closing and approach stay in the part frame."""
    if mode == "part":
        return identity_frame()
    c = surface.points.mean(axis=0)
    scale = np.ones(3)
    if mode == "centered_length":
        k = int(np.argmax(np.ptp(surface.points, axis=0)))
        scale[k] = reference / max(float(np.ptp(surface.points[:, k])), 1e-6)
    elif mode != "centered":
        raise ValueError(f"frame mode must be one of {FRAME_MODES}, got {mode!r}")
    return CategoryFrame(c, np.eye(3), scale)


@dataclass(frozen=True)
class InstanceGeometry:
    """One instance in a scene: surface in its body frame, its pose in the world, the robot base's pose."""

    name: str
    surface: Surface
    rot: np.ndarray  # (3, 3) body frame -> world
    pos: np.ndarray  # (3,) body origin in the world
    base_rot: np.ndarray  # (3, 3) robot base frame -> world
    base_pos: np.ndarray  # (3,)
    up: np.ndarray | None = None  # body-frame direction of world up at rest (mug)
    model: str = ""  # asset name (handle model, mug model)

    def to_base_point(self, p: np.ndarray) -> np.ndarray:
        return self.base_rot.T @ (self.rot @ np.asarray(p) + self.pos - self.base_pos)

    def to_base_vec(self, v: np.ndarray) -> np.ndarray:
        return self.base_rot.T @ (self.rot @ np.asarray(v))

    def robot_in_body(self) -> np.ndarray:
        return self.rot.T @ (self.base_pos - self.pos)


@dataclass(frozen=True)
class CategoryTarget:
    """The label of one instance, instance body frame (metres, unit vectors)."""

    kind: str
    point: np.ndarray
    centre: np.ndarray
    closing: np.ndarray
    approach: np.ndarray
    path: np.ndarray  # zeros if the sources hardly moved
    motion: np.ndarray | None  # part frame vector x rot -> body frame; None for a mug
    score: float  # peak score in [0, 1] of the field on this instance
    region_points: int
    region_radius_m: float

    def in_base(self, geom: InstanceGeometry) -> dict:
        """point, centre (m) and closing, approach, path, motion (unit) in the robot base frame."""
        out = {
            "point": geom.to_base_point(self.point),
            "centre": geom.to_base_point(self.centre),
            "closing": unit(geom.to_base_vec(self.closing)),
            "approach": unit(geom.to_base_vec(self.approach)),
            "path": _unit0(geom.to_base_vec(self.path)),
            "motion": np.zeros(3) if self.motion is None else _unit0(geom.to_base_vec(self.motion)),
        }
        return out


def _unit0(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else np.zeros(3)


@dataclass
class CategoryModel:
    kind: str
    field: CategoryField
    handle_reference: float = (
        0.0  # mug: the sources' median handle reach (category units); drawer: median handle length (m)
    )
    frame_mode: str = "part"  # drawer: one of FRAME_MODES
    motion_part: np.ndarray | None = None  # drawer: mean joint-axis x sign in the part frame
    width: float = 0.0  # median opening before the grasp, m (0 if unknown)
    hold_width: float = 0.0  # median fingertip distance at the grasp, m (0 if unknown)
    info: dict = field(default_factory=dict)
    _tree: cKDTree | None = field(default=None, repr=False)

    @property
    def source(self) -> str:
        return SOURCE_PREFIX + self.kind

    @property
    def is_mug(self) -> bool:
        return self.kind == "mug_handle"

    def frame_for(self, geom: InstanceGeometry) -> CategoryFrame:
        """The category frame of an instance, with the handle alignment for a mug (AFFO-18 `length`, unchanged)."""
        if not self.is_mug:
            return handle_frame(geom.surface, self.frame_mode, self.handle_reference)
        frame = fit_frame(geom.surface.points, geom.up)
        reach = align.handle_reach(align.instance_points(frame, geom.surface.points))
        return align.AlignedFrame(
            frame.origin, frame.rotation, frame.scale, align.length_warp(reach, self.handle_reference)
        )

    def carried(self, geom: InstanceGeometry, robot: np.ndarray | None = None) -> Carried:
        if self._tree is None:
            self._tree = cKDTree(self.field.points)
        frame = self.frame_for(geom)
        c = carry(self.field, frame, geom.surface, tree=self._tree)
        if self.is_mug:
            c = window_by_robot(c, frame, geom.robot_in_body() if robot is None else robot, True)
        return c

    def target(
        self,
        geom: InstanceGeometry,
        robot: np.ndarray | None = None,
        near: np.ndarray | None = None,
        at: np.ndarray | None = None,
    ) -> CategoryTarget:
        """`at` (body frame): read the label AT this place (the surface point nearest to it) instead of at the peak
        near `near`; for another feasible grasp on the same handle (counterfactuals), whose record must move with it."""
        c = self.carried(geom, robot)
        return select_target(self, c, near, at)


def select_target(
    model: CategoryModel, c: Carried, near: np.ndarray | None = None, at: np.ndarray | None = None
) -> CategoryTarget:
    """Pick the contact region of a carried field (see the module doc) and read the label from it."""
    score = c.score
    cand = np.ones(len(score), bool) if near is None else np.linalg.norm(c.points - near, axis=1) <= SNAP_RADIUS_M
    if not cand.any() or score[cand].max() <= 0:
        raise ValueError("the category field scores nowhere (near the demonstrated contact)")
    peak = int(np.flatnonzero(cand)[np.argmax(score[cand])])
    if at is not None:  # the requested place: the nearest scored surface point (<= AT_RADIUS_M); region built around it
        d = np.linalg.norm(c.points - at, axis=1)
        finite = (
            np.isfinite(c.axis).all(1)
            & (np.linalg.norm(c.axis, axis=1) > 1e-9)
            & np.isfinite(c.approach).all(1)
            & np.isfinite(c.offset).all(1)
        )
        ok = (d <= AT_RADIUS_M) & (score > 0) & finite
        if not ok.any():
            raise ValueError(
                "the category field scores nowhere within %.0f cm of the requested place" % (100 * AT_RADIUS_M)
            )
        peak = int(np.flatnonzero(ok)[np.argmin(d[ok])])
    region = (score >= REGION_FRACTION * score[peak]) & (
        np.linalg.norm(c.points - c.points[peak], axis=1) <= REGION_RADIUS_M
    )
    if at is not None:
        region &= finite
    w = score[region]
    centroid = (c.points[region] * w[:, None]).sum(0) / w.sum()
    snap = int(np.argmin(np.linalg.norm(c.points - centroid, axis=1)))
    point = c.points[peak] if at is not None else c.points[snap]
    closing = canonical_line(line_mean(c.axis[region] * np.sqrt(w)[:, None]))
    approach = (c.approach[region] * w[:, None]).sum(0)
    approach = approach - (approach @ closing) * np.asarray(closing)
    path = (c.path[region] * w[:, None]).sum(0)
    offset = (c.offset[region] * w[:, None]).sum(0) / w.sum()
    return CategoryTarget(
        model.kind,
        point,
        point + offset,
        np.asarray(closing),
        unit(approach),
        _unit0(path),
        None if model.motion_part is None else model.motion_part.copy(),
        float(score[peak]),
        int(region.sum()),
        float(np.linalg.norm(c.points[region] - point, axis=1).max()),
    )


def build_model(
    kind: str,
    sources: Sequence[CategorySource],
    motion_part: np.ndarray | None = None,
    width: float = 0.0,
    hold_width: float = 0.0,
    info: dict | None = None,
    frame_mode: str = "part",
) -> CategoryModel:
    """A model from source instances. Mug: sources get the length alignment to their median reach, then the ring
    treatment (AFFO-18's best treatment); drawer: sources as they are."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    reference = 0.0
    if kind == "mug_handle":
        reaches = [align.handle_reach(align.instance_points(s.frame, s.surface.points)) for s in sources]
        reference = float(np.median(reaches))
        sources = [
            CategorySource(
                s.name,
                s.surface,
                align.AlignedFrame(s.frame.origin, s.frame.rotation, s.frame.scale, align.length_warp(r, reference)),
                s.grasps,
                s.robot,
            )
            for s, r in zip(sources, reaches)
        ]
        sources = ring_filled(sources, True)
    else:
        reference = float(np.median([handle_length(s.surface.points) for s in sources]))
        sources = [
            CategorySource(s.name, s.surface, handle_frame(s.surface, frame_mode, reference), s.grasps, s.robot)
            for s in sources
        ]
    return CategoryModel(
        kind,
        build_field(sources),
        handle_reference=reference,
        frame_mode=frame_mode if kind == "drawer_handle" else "part",
        motion_part=None if motion_part is None else unit(motion_part),
        width=width,
        hold_width=hold_width,
        info=info or {},
    )


def to_label_target(
    model: CategoryModel, t: CategoryTarget, geom: InstanceGeometry, inst: int, kind: str, sigma_m: float
) -> Target:
    """The `labels.Target` the existing painters take; `source` is `category:<kind>`."""
    b = t.in_base(geom)
    return Target(inst, kind, b["point"], b["closing"], b["approach"], sigma_m, model.source)


def to_record(
    model: CategoryModel,
    t: CategoryTarget,
    geom: InstanceGeometry,
    role: str,
    motion: Motion | None = None,
    meta: dict | None = None,
) -> Record:
    """`interaction_record/v1` of the category label, robot base frame; the source is in `Grasp.kind` and `meta`."""
    b = t.in_base(geom)
    grasp = Grasp(
        "g0",
        model.source,
        b["point"].tolist(),
        b["approach"].tolist(),
        b["closing"].tolist(),
        model.width,
        model.hold_width,
    )
    part = Part(geom.name, role, "base", "oracle", 1.0, geom.model)
    prov = {k: model.source for k in ("point", "closing", "approach")}
    prov |= {"width": f"{model.source}: median over the source grasps", "hold_width": f"{model.source}: median"}
    if motion is not None:
        prov["motion"] = (
            "joint of the instance in the scene (category check: " + model.source + " part-frame direction)"
        )
    m = {
        "label_source": model.source,
        "units": UNITS,
        "centre_base_m": b["centre"].tolist(),
        "path_base": b["path"].tolist(),
        "motion_base": b["motion"].tolist(),
        "category_frame": "category frame of AFFO-15 with handle length aligned (AFFO-18)"
        if model.is_mug
        else "part frame, origin at the handle body origin",
        "peak_score": t.score,
        "region_points": t.region_points,
        "region_radius_m": t.region_radius_m,
        **(meta or {}),
    }
    return Record(part, [grasp], motion, selected="g0", meta=m, frame="base", provenance=prov)


def save_model(model: CategoryModel, path: Path | str) -> None:
    f = model.field
    np.savez_compressed(
        path,
        points=f.points,
        total=f.total,
        tensor=f.tensor,
        approach=f.approach,
        offset=f.offset,
        path=f.path,
        meta=json.dumps(
            {
                "kind": model.kind,
                "grasps": f.grasps,
                "sources": list(f.sources),
                "handle_reference": model.handle_reference,
                "motion_part": None if model.motion_part is None else model.motion_part.tolist(),
                "width": model.width,
                "hold_width": model.hold_width,
                "info": model.info,
                "frame_mode": model.frame_mode,
            }
        ),
    )


def load_model(path: Path | str) -> CategoryModel:
    with np.load(path, allow_pickle=False) as d:
        m = json.loads(str(d["meta"]))
        f = CategoryField(
            d["points"],
            d["total"],
            d["tensor"],
            d["approach"],
            d["offset"],
            d["path"],
            m["grasps"],
            tuple(m["sources"]),
        )
    mp = None if m["motion_part"] is None else np.asarray(m["motion_part"])
    return CategoryModel(
        m["kind"],
        f,
        handle_reference=m["handle_reference"],
        frame_mode=m.get("frame_mode", "part"),
        motion_part=mp,
        width=m["width"],
        hold_width=m["hold_width"],
        info=m["info"],
    )
