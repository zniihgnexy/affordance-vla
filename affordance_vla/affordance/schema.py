"""Data layout of the affordance module (AFFO-52, S1-1): cameras, the dense per-view map, the 3D point map.

The module has three layers. Layer 1 is a dense map per view (`ViewMap`), layer 2 the same maps lifted to the robot
base frame and merged over views (`lift.py`), layer 3 the sparse `interaction_record/v1` decoded from them (`decode.py`,
`record.py`). Only numpy is used: nothing here knows a simulator or a VLA.

Conventions
-----------
- Frames: pixel (u right, v down, pixel centres at +0.5), camera in the OpenCV convention (x right, y down, z forward),
  robot base frame (metres, z up, x forward). `Camera.T_base_cam` maps camera coordinates to base coordinates.
- Depth is the z coordinate in the camera (metres along the optical axis), not the distance to the camera centre.
- `dir2` holds (cos 2t, sin 2t) of the image angle t (atan2(dv, du)) of the closing line at that pixel: a line, not an
  arrow, so t and t + 180 degrees are the same grasp, and the pair is smooth across that wrap.
- `inst`: id of the instance or part the pixel shows. `IGNORE` (-1): the surface may well be interactable, but no label
  exists for it (an object or part of the scene nobody demonstrated). It is neither positive nor negative: a loss or a
  metric skips it. `BACKGROUND` (0): everything else (walls, floor, counters, the robot): a labelled negative.
  Ids >= 1 name labelled instances; `ViewMap.kinds` maps each to its kind ("drawer_handle", "object:mug", ...).
- Optional layers, off by default, added only when the 2D layers lose too much 3D (see the S1-1 note):
  `dir3d` (6, H, W): the closing line as the symmetric matrix l l^T (xx, yy, zz, xy, xz, yz) in the base frame, an
  undirected 3D field; `appr3d` (3, H, W): the approach direction (a unit vector, base frame); `cdepth` (H, W): the
  z-depth, in this camera, of the contact point the cell belongs to (the contact, not the visible surface: it can be
  behind it), where the score is above a small threshold.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

IGNORE = -1
BACKGROUND = 0
SYM6 = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))  # the order of the dir3d channels


@dataclass(frozen=True)
class Camera:
    """A pinhole camera: intrinsics K (3x3), pose in the robot base frame, image size (height, width)."""

    name: str
    K: np.ndarray
    T_base_cam: np.ndarray
    size: tuple[int, int]

    @property
    def centre(self) -> np.ndarray:
        return np.asarray(self.T_base_cam)[:3, 3]

    @property
    def R(self) -> np.ndarray:
        return np.asarray(self.T_base_cam)[:3, :3]

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "K": np.asarray(self.K).tolist(),
            "T_base_cam": np.asarray(self.T_base_cam).tolist(),
            "size": list(self.size),
        }

    @classmethod
    def from_dict(cls, d: dict) -> Camera:
        return cls(d["name"], np.asarray(d["K"], float), np.asarray(d["T_base_cam"], float), tuple(d["size"]))

    def with_size(self, size: tuple[int, int]) -> Camera:
        """The same camera for an image of another size (intrinsics scaled)."""
        sy, sx = size[0] / self.size[0], size[1] / self.size[1]
        return Camera(self.name, np.diag([sx, sy, 1.0]) @ np.asarray(self.K, float), self.T_base_cam, tuple(size))


@dataclass
class ViewMap:
    """The dense map of one view (layer 1). All arrays are (H, W) or (C, H, W); H, W may be patch counts."""

    camera: Camera
    score: np.ndarray  # (H, W) float, 0..1: how much this pixel belongs to a place to act on
    dir2: np.ndarray  # (2, H, W): cos 2t, sin 2t of the closing line's image angle
    depth: np.ndarray  # (H, W) metres, 0 where unknown
    inst: np.ndarray  # (H, W) int: IGNORE, BACKGROUND or an instance id
    conf: np.ndarray  # (H, W) float, 0..1
    kinds: dict[int, str] = field(default_factory=dict)  # instance id -> kind
    patch: int = 1  # pixels per cell side: 1 = pixel resolution, 16 = the VLM encoder's patch grid
    dir3d: np.ndarray | None = None
    appr3d: np.ndarray | None = None
    offset: np.ndarray | None = (
        None  # (2, H, W) optional: where inside the cell the score is centred (pixels, 0..patch)
    )
    cdepth: np.ndarray | None = (
        None  # (H, W) optional: z-depth of the contact point, metres (0 where there is no score)
    )

    def __post_init__(self) -> None:
        h, w = self.score.shape
        for name in ("depth", "inst", "conf"):
            if getattr(self, name).shape != (h, w):
                raise ValueError(f"{name} {getattr(self, name).shape} does not match the score map {(h, w)}")
        if self.dir2.shape != (2, h, w):
            raise ValueError(f"dir2 must be (2, {h}, {w}), got {self.dir2.shape}")
        if self.dir3d is not None and self.dir3d.shape != (6, h, w):
            raise ValueError(f"dir3d must be (6, {h}, {w}), got {self.dir3d.shape}")
        if self.appr3d is not None and self.appr3d.shape != (3, h, w):
            raise ValueError(f"appr3d must be (3, {h}, {w}), got {self.appr3d.shape}")
        if self.cdepth is not None and self.cdepth.shape != (h, w):
            raise ValueError(f"cdepth must be ({h}, {w}), got {self.cdepth.shape}")

    @property
    def shape(self) -> tuple[int, int]:
        return self.score.shape

    @property
    def valid(self) -> np.ndarray:
        """Cells that count in a loss or a metric: everything except IGNORE."""
        return self.inst != IGNORE

    def pixel_of(self, rows, cols) -> np.ndarray:
        """Pixel coordinates (u, v) of the centres of cells (rows, cols), in the full-resolution image."""
        return np.stack([(np.asarray(cols) + 0.5) * self.patch, (np.asarray(rows) + 0.5) * self.patch], axis=-1)


def sym6(line: np.ndarray) -> np.ndarray:
    """The dir3d channels of unit lines (..., 3) -> (..., 6)."""
    return np.stack([line[..., i] * line[..., j] for i, j in SYM6], axis=-1)


def sym6_top_line(m: np.ndarray) -> np.ndarray:
    """The unit line (3,) that the symmetric matrix given by 6 channels (a weighted sum of l l^T) points along."""
    mat = np.zeros((3, 3))
    for k, (i, j) in enumerate(SYM6):
        mat[i, j] = mat[j, i] = m[k]
    vec = np.linalg.eigh(mat)[1][:, -1]
    return vec


@dataclass
class PointMap:
    """Layer 2: the maps of all views lifted to the base frame. `points[k]` is (H, W, 3) for view k."""

    cameras: list[Camera]
    points: list[np.ndarray]
    valid: list[np.ndarray]  # (H, W) bool: a finite depth and not IGNORE
