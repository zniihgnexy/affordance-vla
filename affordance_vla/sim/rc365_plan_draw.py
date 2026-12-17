"""Route D (AFFO-20): the plan drawn on the camera images the policy reads.

The contact is a red disc, the approach an orange arrow ending at it, the closing line a green segment through it, the
part's motion a blue arrow from it, and the turn axis of a hinge a purple segment through it. Everything is projected
with the fixed pose of the two agent-view cameras in the robot base frame (`configs/rc365_plan/cameras_base.json`,
made by `scripts/rc365/camera_in_base.py`), so no simulator is needed: the plan vector and the gripper position
relative to the base (both in the base frame) are enough. The model sees the drawing, nothing else changes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from affordance_vla.plan.rc365_plan import SLICES, plan_contact

CAMERAS_JSON = Path(__file__).resolve().parents[2] / "configs/rc365_plan/cameras_base.json"
# the wrist camera moves with the gripper, so it has no fixed pose: not drawn
DRAWN_CAMERAS = ("robot0_agentview_left", "robot0_agentview_right")
COLOURS = {"contact": (230, 30, 30), "approach": (255, 150, 0), "closing": (30, 200, 60), "motion": (40, 90, 255),
           "turn": (170, 60, 220)}
ARROW_M, LINE_M = 0.10, 0.05  # drawn lengths: approach and motion arrows, half of the closing and turn segments


def load_cameras(path: Path = CAMERAS_JSON) -> dict[str, dict]:
    raw = json.loads(Path(path).read_text())
    return {name: {"pos": np.array(c["pos"]), "rot": np.array(c["rot"]), "focal": c["focal"], "size": c["size"]}
            for name, c in raw.items()}


def project(camera: dict, points: np.ndarray, image_size: int) -> np.ndarray:
    """(N, 2) pixels (x right, y down) of base-frame points; MuJoCo cameras look along their -z axis."""
    local = (np.atleast_2d(points) - camera["pos"]) @ camera["rot"]
    depth = np.where(-local[:, 2] > 1e-6, -local[:, 2], np.nan)
    scale = image_size / camera["size"]
    half = image_size / 2
    return np.stack([half + scale * camera["focal"] * local[:, 0] / depth,
                     half - scale * camera["focal"] * local[:, 1] / depth], axis=1)


def _segment(draw: ImageDraw.ImageDraw, camera: dict, size: int, start, end, colour, arrow: bool, width: int) -> None:
    (u0, v0), (u1, v1) = project(camera, np.array([start, end]), size)
    if not np.isfinite([u0, v0, u1, v1]).all():
        return
    draw.line([(u0, v0), (u1, v1)], fill=colour, width=width)
    length = np.hypot(u1 - u0, v1 - v0)
    if arrow and length > 4:
        along = np.array([u1 - u0, v1 - v0]) / length
        side = np.array([-along[1], along[0]])
        back = np.array([u1, v1]) - 6 * along
        head = [(u1, v1), tuple(back + 3 * side), tuple(back - 3 * side)]
        draw.polygon(head, fill=colour)


def draw_plan(image: Image.Image, plan: np.ndarray, gripper: np.ndarray, camera: dict) -> Image.Image:
    """A copy of `image` with the plan drawn; the image itself when the plan is none (all zeros)."""
    contact = plan_contact(plan, gripper)
    if contact is None:
        return image
    canvas = image.copy()
    draw, size = ImageDraw.Draw(canvas), canvas.size[0]
    width = max(1, round(size / 112))
    approach, closing = plan[SLICES["approach"]], plan[SLICES["closing"]]
    motion, turn = plan[SLICES["motion"]], plan[SLICES["turn"]]
    if np.linalg.norm(approach) > 0:
        _segment(draw, camera, size, contact - ARROW_M * approach, contact, COLOURS["approach"], True, width)
    if np.linalg.norm(closing) > 0:
        _segment(draw, camera, size, contact - LINE_M * closing, contact + LINE_M * closing,
                 COLOURS["closing"], False, width)
    if np.linalg.norm(motion) > 0:
        _segment(draw, camera, size, contact, contact + ARROW_M * motion, COLOURS["motion"], True, width)
    if np.linalg.norm(turn) > 0:
        _segment(draw, camera, size, contact - LINE_M * turn, contact + LINE_M * turn, COLOURS["turn"], False, width)
    (u, v), = project(camera, contact, size)
    if np.isfinite([u, v]).all():
        radius = max(2, round(size / 64))
        draw.ellipse([u - radius, v - radius, u + radius, v + radius], fill=COLOURS["contact"], outline=(255, 255, 255))
    return canvas


def draw_plan_on_views(images: list[Image.Image], keys: tuple[str, ...], plan: np.ndarray, gripper: np.ndarray,
                       cameras: dict[str, dict]) -> list[Image.Image]:
    """`images` ordered as `keys` (camera names), with the plan drawn on the cameras that have a fixed pose."""
    return [draw_plan(img, plan, gripper, cameras[key]) if key in DRAWN_CAMERAS else img
            for img, key in zip(images, keys)]
