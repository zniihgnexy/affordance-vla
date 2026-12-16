"""The rim grasp of a mug as a category template, defined by geometry alone (AFFO-81; numpy + scipy, no simulator,
no demonstration).

The handle template (`category:mug_handle`) is the sum of 103 demonstrated grasps. No demonstration grasps the rim,
so this template is
written down instead. In the mug's category frame (origin at the centre of the base, x towards the handle, z up; x
and y in body radii, z
in body heights):

- contact zone: the ring at the top of the wall, z = 1 and radius = 1 (`RIM_Z`, `RIM_R`);
- not the side of the handle: the score is 0 within `AVOID_DEG` of the handle's azimuth (a hand over the handle is
in the way);
- score along the ring, from the angular distance phi to the handle azimuth (0 .. 180 deg): (1 - cos phi) / 2, so
the point opposite the
  handle scores 1 and the score falls off smoothly towards the handle; on a surface it also falls linearly with the
  distance to the ring;
- approach: straight down (0, 0, -1); closing line: radial (cos a, sin a, 0), one finger inside the cup and one
outside, on the wall.

`rim_template()` returns the points, score, closing and approach arrays of the `affordance_map_template/v1` file;
`rim_grasp()` carries the
template to a real mug surface and returns the grasp (centre, closing, approach in metres) a gripper is asked to take.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

RIM_R, RIM_Z = 1.0, 1.0
AVOID_DEG = 45.0
RING_POINTS = 360  # one template point per degree of azimuth
MAX_DISTANCE = (
    0.15  # category units: surface points farther than this from the ring score 0 (the handle template's rule)
)
# the contact is the centroid of the surface points scoring at least this share of the peak, within the radius below
REGION_FRACTION = 0.8
REGION_RADIUS_M = 0.03
DEPTH_M = 0.015  # the fingertips go this far below the top of the wall (metres)


@dataclass(frozen=True)
class RimTemplate:
    points: np.ndarray  # (N, 3) category frame
    score: np.ndarray  # (N,) in [0, 1]
    closing: np.ndarray  # (N, 3) unit line, radial
    approach: np.ndarray  # (N, 3) unit, palm to fingertips (down)
    azimuth: np.ndarray  # (N,) radians, 0 = towards the handle


def ring_score(azimuth: np.ndarray, avoid_deg: float = AVOID_DEG) -> np.ndarray:
    """Score of the ring at `azimuth` (radians from the handle): 0 near the handle, 1 opposite it."""
    phi = np.abs((np.asarray(azimuth, float) + np.pi) % (2 * np.pi) - np.pi)
    return np.where(np.degrees(phi) <= avoid_deg, 0.0, (1.0 - np.cos(phi)) / 2.0)


def rim_template(n: int = RING_POINTS) -> RimTemplate:
    a = np.arange(n) * 2 * np.pi / n
    radial = np.stack([np.cos(a), np.sin(a), np.zeros(n)], axis=1)
    points = radial * RIM_R + np.array([0.0, 0.0, RIM_Z])
    return RimTemplate(points, ring_score(a), radial, np.tile([0.0, 0.0, -1.0], (n, 1)), a)


def carried_rim_score(t: RimTemplate, category_points: np.ndarray) -> np.ndarray:
    """The template score on surface points given in the category frame: the score of the nearest ring point,
    falling linearly to 0 at
    `MAX_DISTANCE` from the ring (so the top of the wall scores highest, the inside and outside of the cup just
    below it less)."""
    dist, near = cKDTree(t.points).query(category_points)
    return np.where(dist <= MAX_DISTANCE, t.score[near] * (1.0 - dist / MAX_DISTANCE), 0.0)


def rim_grasp(
    points_body: np.ndarray, frame, up: np.ndarray, t: RimTemplate | None = None, depth_m: float = DEPTH_M
) -> dict:
    """The rim grasp on a real mug: surface `points_body` (its body frame), its category `frame`
    (`plan.category_frame.fit_frame`) and `up`
    (the body-frame direction of up).

    The template is carried to the surface by nearest ring point; the contact is the centroid of the highest-scoring
    region (the wall top
    opposite the handle); the fingertips (the grasp centre) are `depth_m` below it; the closing line is horizontal
    and radial from the
    body's axis, the approach points down. Everything in the body frame, metres / unit vectors."""
    t = t or rim_template()
    pts = np.asarray(points_body, float)
    score = carried_rim_score(t, frame.point_to_category(pts))
    if score.max() <= 0:
        raise ValueError("no surface point near the rim ring")
    peak = int(np.argmax(score))
    near = (score >= REGION_FRACTION * score[peak]) & (np.linalg.norm(pts - pts[peak], axis=1) <= REGION_RADIUS_M)
    contact = pts[near].mean(0)
    up = np.asarray(up, float) / np.linalg.norm(up)
    axis_point = frame.origin + ((contact - frame.origin) @ up) * up  # the body's axis at the contact's height
    radial = contact - axis_point
    radial = radial - (radial @ up) * up
    radial /= np.linalg.norm(radial)
    return {
        "contact": contact,
        "centre": contact - depth_m * up,
        "closing": radial,
        "approach": -up,
        "score": float(score[peak]),
        "region_points": int(near.sum()),
    }


def gripper_frame(closing: np.ndarray, approach: np.ndarray) -> np.ndarray:
    """Rotation of the gripper site (columns x = closing, y, z = approach), as `rc365_category_data.mug_sources`
    reads a grasp
    (closing = ee x axis, approach = ee z axis)."""
    x = np.asarray(closing, float) / np.linalg.norm(closing)
    z = np.asarray(approach, float)
    z = z - (z @ x) * x
    z /= np.linalg.norm(z)
    return np.stack([x, np.cross(z, x), z], axis=1)
