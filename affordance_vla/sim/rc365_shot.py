"""Stills of a replayed RoboCasa365 demonstration with its labels drawn into the 3D scene: a free camera on the contact
point, and the task's own cameras, through robosuite's offscreen renderer (software on the server, GLFW on macOS).
The labels are extra geoms of the render scene (`live_view.add_to_scene`), so a still shows what the viewer shows."""

from __future__ import annotations

from contextlib import contextmanager

import cv2
import numpy as np

from affordance_vla.sim import rc365_label_draw as draw
from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.live_view import add_to_scene

MAX_RAY_HITS = 64  # the touched object and the fingers are several geoms; the ray steps over each
NEAR_CONTACT_M = 0.06  # a hit this close to the contact is the touched object or the fingers on it, not an obstacle


@contextmanager
def scene_additions(drawing: draw.Drawing | None):
    """While active, every scene robosuite's renderer builds also holds the drawing's markers and lines.

    mujoco.Renderer on the same model loses RoboCasa's textures, so the stills use robosuite's own render context and
    add the labels as extra geoms right after it has built the scene (`mujoco.mjv_updateScene`)."""
    import mujoco

    original = mujoco.mjv_updateScene

    def with_labels(*args, **kwargs):
        original(*args, **kwargs)
        if drawing is not None:
            add_to_scene(args[6], drawing.markers, drawing.lines)

    mujoco.mjv_updateScene = with_labels
    try:
        yield
    finally:
        mujoco.mjv_updateScene = original


def _sight_is_free(env, contact: np.ndarray, azimuth_deg: float, elevation_deg: float, distance: float) -> bool:
    """True if nothing lies between the contact point and a camera at this azimuth / elevation, apart from what sits
    within NEAR_CONTACT_M of the contact: the kitchen and the robot's own arm and body both block the sight (MuJoCo
    free-camera convention: the camera looks along (cos el cos az, cos el sin az, sin el))."""
    import mujoco

    model, data = env.sim.model._model, env.sim.data._data
    az, el = np.radians(azimuth_deg), np.radians(elevation_deg)
    toward_camera = -np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    start, remaining = np.asarray(contact, dtype=float) + 0.01 * toward_camera, distance - 0.01
    geom, traveled = np.zeros(1, dtype=np.int32), 0.0
    for _ in range(MAX_RAY_HITS):  # step over what touches the contact point, stop at the first thing beyond it
        hit = mujoco.mj_ray(model, data, start, toward_camera, None, 1, -1, geom)
        if hit < 0 or hit > remaining:
            return True
        if traveled + hit > NEAR_CONTACT_M:
            return False  # the kitchen or the robot's own body, not the part being touched
        traveled += hit + 1e-3
        start, remaining = start + (hit + 1e-3) * toward_camera, remaining - hit - 1e-3
    return False  # more hits than the cap: not shown to be free


def _aim_free_camera(env, drawing: draw.Drawing, approach: np.ndarray, picture: dict) -> bool:
    """Point robosuite's free camera at the contact point, from the first side (of `azimuth_offsets_deg`, around the
    approach direction, at each of `elevations_deg`) whose line of sight neither the kitchen nor the robot blocks.
    False when every side is blocked: the caller then uses the robot's own camera `picture.fallback_camera`."""
    import mujoco

    cam = env.sim._render_context_offscreen.cam
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = drawing.contact
    cam.distance = float(picture["distance_m"])
    base = float(np.degrees(np.arctan2(approach[1], approach[0])))
    tries = [(e, o) for e in picture["elevations_deg"] for o in picture["azimuth_offsets_deg"]]
    free = [t for t in tries if _sight_is_free(env, drawing.contact, base + t[1], t[0], cam.distance)]
    cam.elevation, offset = free[0] if free else (picture["elevations_deg"][-1], picture["azimuth_offsets_deg"][0])
    cam.azimuth = base + offset
    return bool(free)


def render(env, step: int, episode: dict, drawing: draw.Drawing | None, camera: str | None, size: tuple[int, int]):
    """One RGB still (H, W, 3, upright) of the recorded state `step` with the labels drawn into the scene; `camera` is a
    camera name, or None for the free camera aimed beforehand. Needs `make_env(offscreen=True)`."""
    rc.set_state(env, episode["states"][step])
    with scene_additions(drawing):
        return env.sim.render(width=size[0], height=size[1], camera_name=camera)[::-1].copy()


def render_close(env, step: int, episode: dict, drawing, approach: np.ndarray, picture: dict, size: tuple[int, int]):
    """The close-up of the contact: the free camera when some side of it is not blocked, else the robot's camera."""
    rc.set_state(env, episode["states"][step])  # the sight is tested in the state that is rendered, not the first one
    free = _aim_free_camera(env, drawing, approach, picture)
    return render(env, step, episode, drawing, None if free else picture["fallback_camera"], size)


def caption(image: np.ndarray, text: str) -> np.ndarray:
    strip = np.full((26, image.shape[1], 3), 255, np.uint8)
    cv2.putText(strip, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    return np.concatenate([strip, image], axis=0)


def touch_still(env, episode: dict, drawing: draw.Drawing, picture: dict, title: str) -> np.ndarray:
    """Close-up of the touch with the labels, and the task's left camera next to it."""
    size = tuple(int(v) for v in picture["size"])
    approach = np.asarray(drawing.lines[1].end) - np.asarray(drawing.lines[1].start)
    close = render_close(env, drawing.step, episode, drawing, approach, picture, size)
    wide = render(env, drawing.step, episode, drawing, "robot0_agentview_left", (size[1], size[1]))
    return caption(np.concatenate([close, wide], axis=1), title)


def strip(env, episode: dict, drawing: draw.Drawing, picture: dict, offsets: tuple[int, ...], title: str) -> np.ndarray:
    """The close-up at `contact step + offset` for each offset (e.g. -30, 0, +25): approach, touch, what follows."""
    size = tuple(int(v) for v in picture["size"])
    approach = np.asarray(drawing.lines[1].end) - np.asarray(drawing.lines[1].start)
    last = len(episode["states"]) - 1
    panels = []
    for offset in offsets:
        step = int(np.clip(drawing.step + offset, 0, last))
        still = render_close(env, step, episode, drawing, approach, picture, size)
        panels.append(caption(still, f"step {step} ({offset:+d} from the touch)"))
    return caption(np.concatenate(panels, axis=1), title)
