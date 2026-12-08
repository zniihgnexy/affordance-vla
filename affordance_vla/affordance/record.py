"""The part-level 3D interaction record `interaction_record/v1` (AFFO-45; moved into the affordance module by AFFO-52).

AFFO-52 added only optional fields, so every record written before (the T1 files) loads unchanged: `Record.frame`
("part" for T1; "base" for records decoded from a map), `Record.provenance` (which map layer or template each field
came from), `Record.decode_log` (which peak, what score), and `Motion` may be absent (an object has no joint).


One record per episode and part: the part (identity, role, parent frame, source, confidence), the candidate grasps
g_k on it, the motion it allows (joint, axis, travel), the feasibility of every candidate along the travel, the
selected candidate g* and a version number. Pure Python and numpy: no simulator, so the Mac can read what the server
wrote. Saved as JSON (`save` / `load`); `from_dict(to_dict(r)) == r`.

Frames and units. Every point and direction is in the PART frame (the frame of the part's body, here the drawer
handle) at the part's pose when the record is made (joint value `motion.q`), metres and unit vectors. For a sliding
joint the axis `u` and the point `c` do not change in the part frame while the part moves, so the grasp frame follows
the part as T^B_E(q) = T^B_P(q) · T^P_E. The closing line `closing` is a line, not a vector: it is stored with its
largest component positive, and the sign carries no meaning. The grasp frame (columns closing, y, approach) has its
origin at the middle of the two fingertips; `approach` points from the palm towards the fingertips.

`source` is "oracle" (read from the simulator's state) or "estimate" (from observations); only "oracle" is written
here. `confidence` is 1.0 for an oracle record.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "interaction_record/v1"
SOURCES = ("oracle", "estimate")
JOINT_TYPES = ("slide", "hinge")
FRAMES = ("part", "base")


def unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    if n < 1e-9:
        raise ValueError("a direction needs a non-zero vector")
    return v / n


def canonical_line(v) -> list[float]:
    """The unit vector of an undirected line with the sign fixed: the first component that is not ~0 is positive."""
    v = unit(v)
    for x in v:
        if abs(x) > 1e-6:
            return (v if x > 0 else -v).tolist()
    return v.tolist()


def line_angle_deg(a, b) -> float:
    """Angle between two undirected lines, 0 to 90 degrees."""
    c = abs(float(unit(a) @ unit(b)))
    return float(np.degrees(np.arccos(min(1.0, c))))


def _vec(x, n: int = 3) -> list[float]:
    arr = np.asarray(x, dtype=float).reshape(-1)
    if arr.shape != (n,):
        raise ValueError(f"expected {n} numbers, got shape {arr.shape}")
    return [float(v) for v in arr]


@dataclass
class Part:
    id: str  # e.g. "stack_4_right_group_1_3_door_handle_main"
    role: str  # what it does: "drawer_handle"
    parent_frame: str  # the body it is attached to: "stack_4_right_group_1_3_door_main"
    source: str = "oracle"
    confidence: float = 1.0
    model: str = ""  # the asset (handle model) name, for the tables


@dataclass
class Grasp:
    id: str  # "g1", "g2"
    kind: str  # the definition it came from (configs/rc365_ring_drawer/candidates.yaml)
    point: list[float]  # p: contact point on the part, part frame
    approach: list[float]  # a: unit, from the palm towards the fingertips
    closing: list[float]  # l: unit line (sign meaningless), the fingers close along it
    width: float  # w: opening of the fingers before the grasp, metres
    hold_width: float  # distance between the pads when closed on the part, metres
    target_pose: dict[str, Any] = field(default_factory=dict)  # {"pos": 3, "rot": 3x3 columns closing, y, approach}
    contact_patch: dict[str, Any] = field(default_factory=dict)  # where the pads touch the part (see "measured")

    def __post_init__(self) -> None:
        self.point, self.approach = _vec(self.point), _vec(unit(self.approach))
        self.closing = canonical_line(self.closing)
        if abs(float(np.dot(self.approach, self.closing))) > 1e-3:
            raise ValueError(f"{self.id}: the closing line must be perpendicular to the approach direction")


@dataclass
class Motion:
    joint_type: str
    joint: str  # the joint's name
    axis: list[float]  # u: unit joint axis, part frame; the part moves by `q - q0` along it
    point: list[float]  # c: a point on the axis, part frame
    open_sign: float  # +1 or -1: the part opens when q changes in this direction (a drawer here: -1)
    q: float  # current joint value, metres
    q_target: float  # q*: the joint value that counts as done (with margin), metres
    q_range: list[float]  # travel limits of the joint, metres
    success_threshold: float = 0.0  # RoboCasa's open fraction that counts as success (0.95); 0 where not used
    target_progress: float = 0.0  # open fraction at q* (success_threshold + margin); 0 where not used

    def __post_init__(self) -> None:
        if self.joint_type not in JOINT_TYPES:
            raise ValueError(f"joint_type must be one of {JOINT_TYPES}, got {self.joint_type!r}")
        self.axis, self.point = _vec(unit(self.axis)), _vec(self.point)
        self.q_range = _vec(self.q_range, 2)
        if self.open_sign not in (1, -1):
            raise ValueError(f"open_sign must be +1 or -1, got {self.open_sign!r}")
        self.open_sign = float(self.open_sign)

    @property
    def travel(self) -> float:
        """Distance the part moves from the current value to q*, metres (positive: q* lies in the opening direction)."""
        return self.open_sign * (self.q_target - self.q)

    @property
    def open_direction(self) -> list[float]:
        """The direction the part moves when it opens, unit, part frame."""
        return [self.open_sign * x for x in self.axis]


@dataclass
class Feasibility:
    """What the interaction sphere found for one grasp along the travel (progress 0 = now, 1 = q*)."""

    grasp: str
    threshold: float  # a step is feasible when the smallest clearance is above this, metres
    min_clearance: float  # smallest over the travel and over finger 1, finger 2 and palm, metres
    min_at_progress: float
    min_part: str  # "finger1" | "finger2" | "palm"
    min_blocker: str  # the geom that is nearest at the minimum
    feasible: list[list[float]]  # progress intervals [from, to] where the clearance is above the threshold
    complete: bool  # feasible over the whole travel
    first_blocked: float | None  # progress where the first infeasible step is, None when complete
    clearance_open_q0: float | None = None  # fingers open to `width`, at the start: the pre-grasp pose
    static: dict[str, Any] = field(default_factory=dict)  # the same summary against the geoms that stay put while the
    # part moves (the drawer's own panel moves with the handle, so its clearance is the same all along the travel)
    # curve: progress (n); clearance and static (n x 3: finger1, finger2, palm)
    curve: dict[str, Any] = field(default_factory=dict)


@dataclass
class Record:
    part: Part
    grasps: list[Grasp]
    motion: Motion | None = None
    feasibility: list[Feasibility] = field(default_factory=list)
    selected: str | None = None  # g*
    version: int = 1
    schema: str = SCHEMA
    meta: dict[str, Any] = field(default_factory=dict)  # episode, seed, config, commit: where the record came from
    frame: str = "part"  # "part": vectors in the part body's frame (T1); "base": the robot base frame (decoded records)
    provenance: dict[str, str] = field(default_factory=dict)  # field name -> "map:score", "template:drawer_handle", ...
    decode_log: list[dict[str, Any]] = field(default_factory=list)  # one entry per candidate: peak, score, view, ...

    def __post_init__(self) -> None:
        ids = [g.id for g in self.grasps]
        if len(set(ids)) != len(ids):
            raise ValueError(f"grasp ids must be unique, got {ids}")
        if self.selected is not None and self.selected not in ids:
            raise ValueError(f"selected {self.selected!r} is not one of {ids}")
        if self.frame not in FRAMES:
            raise ValueError(f"frame must be one of {FRAMES}, got {self.frame!r}")
        if self.part.source not in SOURCES:
            raise ValueError(f"part.source must be one of {SOURCES}, got {self.part.source!r}")

    def grasp(self, grasp_id: str) -> Grasp:
        return next(g for g in self.grasps if g.id == grasp_id)

    def with_selected(self, grasp_id: str) -> Record:
        """A copy with another g*; the version goes up by one (an edit of the record, not of the scene)."""
        return Record.from_dict({**self.to_dict(), "selected": grasp_id, "version": self.version + 1})

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self), default=_json_default))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Record:
        if d.get("schema") != SCHEMA:
            raise ValueError(f"unknown record schema {d.get('schema')!r}, expected {SCHEMA!r}")
        return cls(
            part=_build(Part, d["part"]),
            grasps=[_build(Grasp, g) for g in d["grasps"]],
            motion=_build(Motion, d["motion"]) if d.get("motion") is not None else None,
            feasibility=[_build(Feasibility, f) for f in d.get("feasibility", [])],
            selected=d.get("selected"),
            version=int(d.get("version", 1)),
            schema=d["schema"],
            meta=d.get("meta", {}),
            frame=d.get("frame", "part"),
            provenance=d.get("provenance", {}),
            decode_log=d.get("decode_log", []),
        )


def _json_default(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    raise TypeError(f"cannot write {type(v).__name__} to JSON")


def _build(cls, d: dict[str, Any]):
    known = {f.name for f in fields(cls)}
    extra = set(d) - known
    if extra:
        raise ValueError(f"{cls.__name__}: unknown fields {sorted(extra)}")
    return cls(**d)


def save(record: Record, path: Path | str) -> None:
    Path(path).write_text(json.dumps(record.to_dict(), indent=1))


def load(path: Path | str) -> Record:
    return Record.from_dict(json.loads(Path(path).read_text()))
