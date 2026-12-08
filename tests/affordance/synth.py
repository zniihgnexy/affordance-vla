"""A synthetic scene with known answers for the affordance tests: a wall at x = 1 m in front of the robot, two cameras,
a labelled handle region on it with a known contact point, closing line and approach direction."""

import numpy as np

from affordance_vla.affordance.labels import Target, paint_view
from affordance_vla.affordance.record import unit
from affordance_vla.affordance.schema import BACKGROUND, IGNORE, Camera

SIZE = 256
WALL_X = 1.0
UP = np.array([0.0, 0.0, 1.0])


def make_camera(pos, look_at, name="cam", size=SIZE, fov_deg=60.0) -> Camera:
    pos, look_at = np.asarray(pos, float), np.asarray(look_at, float)
    z = unit(look_at - pos)
    x = unit(np.cross(z, UP))
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], axis=1)
    T[:3, 3] = pos
    f = 0.5 * size / np.tan(np.radians(fov_deg) / 2)
    return Camera(name, np.array([[f, 0, size / 2], [0, f, size / 2], [0, 0, 1.0]]), T, (size, size))


def wall_depth(camera: Camera) -> np.ndarray:
    """z-depth of the plane x = WALL_X seen by the camera."""
    K = camera.K
    v, u = np.mgrid[0:SIZE, 0:SIZE]
    d_cam = np.stack([(u + 0.5 - K[0, 2]) / K[0, 0], (v + 0.5 - K[1, 2]) / K[1, 1], np.ones((SIZE, SIZE))], axis=-1)
    d_base = d_cam @ camera.R.T
    t = (WALL_X - camera.centre[0]) / d_base[..., 0]
    return np.where(t > 0, t, 0.0).astype(np.float32)


def wall_points(camera: Camera, depth: np.ndarray) -> np.ndarray:
    from affordance_vla.affordance.lift import lift_depth

    return lift_depth(camera, depth)


def two_cameras():
    return [
        make_camera([0, 0.35, 1.4], [WALL_X, 0.0, 0.9], "left"),
        make_camera([0, -0.35, 1.4], [WALL_X, 0.0, 0.9], "right"),
    ]


def region(points: np.ndarray, centre, half_y, half_z) -> np.ndarray:
    c = np.asarray(centre)
    return (np.abs(points[..., 1] - c[1]) < half_y) & (np.abs(points[..., 2] - c[2]) < half_z)


def scene(targets_spec, ignore_centre=None, with_3d=False, cams=None, **paint):
    """Views of the wall with one handle region per spec dict(inst, kind, point, closing, approach, half_y, half_z);
    `paint`: more arguments for `paint_view` (with_cdepth, require_pixels, mode)."""
    cams = cams or two_cameras()
    views = []
    for cam in cams:
        depth = wall_depth(cam)
        pts = wall_points(cam, depth)
        inst = np.full((SIZE, SIZE), BACKGROUND, np.int32)
        targets = []
        for s in targets_spec:
            inst[region(pts, s["point"], s["half_y"], s["half_z"])] = s["inst"]
            targets.append(
                Target(
                    s["inst"], s["kind"], np.asarray(s["point"], float), unit(s["closing"]), unit(s["approach"]), 0.02
                )
            )
        if ignore_centre is not None:
            inst[region(pts, ignore_centre, 0.10, 0.10) & (inst == BACKGROUND)] = IGNORE
        views.append(paint_view(cam, depth, inst, targets, with_3d, **paint))
    return views


HANDLE = dict(
    inst=1,
    kind="drawer_handle",
    point=[WALL_X, 0.05, 0.9],
    closing=[0, 0.6, 0.8],
    approach=[1, 0, 0],
    half_y=0.12,
    half_z=0.04,
)
