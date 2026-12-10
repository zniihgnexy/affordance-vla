"""R0 review: the replay overlay of one simulator frame: heat of the map, planned and true contact, gripper trajectory
(OpenCV on the uint8 image; no simulator import, the camera is a dict of `rc365_project.camera_from`).

Colours are the fixed ones of the review standard (AFFO-49 comment `01a25b9e`, section 1): truth green, what the plan
was given (the map's, or the true one in the true-plan run) blue, executed gripper path orange, the map's own points
red/viridis.
"""

from __future__ import annotations

import cv2
import numpy as np

from affordance_vla.sim.rc365_project import caption, draw_map, draw_point, project

GREEN, BLUE, ORANGE = (30, 160, 80), (40, 90, 230), (245, 140, 20)


def draw_path(image: np.ndarray, cam: dict, points: np.ndarray, colour=ORANGE, width: int = 2) -> None:
    """The polyline of world points `points` (N, 3) as seen by `cam`; segments with a point behind the camera are skipped."""
    if len(points) < 2:
        return
    uv, depth = project(cam, points)
    for k in range(len(points) - 1):
        if np.isfinite(uv[k : k + 2]).all() and (depth[k : k + 2] > 0).all():
            a, b = (tuple(int(v) for v in p) for p in uv[k : k + 2])
            cv2.line(image, a, b, colour, width, cv2.LINE_AA)


def overlay_frame(
    base: np.ndarray,
    cam: dict,
    plan_world: np.ndarray | None,
    true_world: np.ndarray,
    path_world: np.ndarray,
    heat: tuple[np.ndarray, np.ndarray] | None = None,
    label: str = "",
) -> np.ndarray:
    """`base` (H, W, 3) uint8 with the overlays drawn and a caption strip on top."""
    image = base.copy()
    if heat is not None and len(heat[0]):
        uv, depth = project(cam, heat[0])
        image = draw_map(image, uv[np.isfinite(uv).all(1)], heat[1][np.isfinite(uv).all(1)], radius=5, alpha=0.45)
    draw_path(image, cam, path_world)
    draw_point(
        image, cam, np.asarray(true_world), GREEN, 8
    )  # a larger green disc under the smaller blue one: both stay visible
    if plan_world is not None:
        draw_point(image, cam, np.asarray(plan_world), BLUE, 4)
    return caption(image, label)


def add_note(image: np.ndarray, text: str) -> np.ndarray:
    """A dark strip at the bottom of `image` with `text` (key frames that are not the event they are named after)."""
    out = image.copy()
    h, w = out.shape[:2]
    cv2.rectangle(out, (0, h - 16), (w, h), (40, 20, 20), -1)
    cv2.putText(out, text, (4, h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 220, 120), 1, cv2.LINE_AA)
    return out
