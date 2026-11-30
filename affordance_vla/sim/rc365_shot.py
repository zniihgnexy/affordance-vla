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

ROBOT_BODY_PREFIXES = ("robot0", "gripper0", "mount0")  # not an obstacle: the gripper is always near the contact
NEAR_CONTACT_M = 0.06  # a hit this close to the contact point is the touched object itself, not an obstacle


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
    """True if nothing but the robot lies between the contact point and a camera at this azimuth / elevation (MuJoCo
    free-camera convention: the camera looks along (cos el cos az, cos el sin az, sin el))."""
    import mujoco

    model, data = env.sim.model._model, env.sim.data._data
    az, el = np.radians(azimuth_deg), np.radians(elevation_deg)
    toward_camera = -np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    start, remaining = np.asarray(contact, dtype=float) + 0.01 * toward_camera, distance - 0.01
    geom, traveled = np.zeros(1, dtype=np.int32), 0.0
    for _ in range(8):  # skip over robot geoms, stop at the first thing of the scene
        hit = mujoco.mj_ray(model, data, start, toward_camera, None, 1, -1, geom)
        if hit < 0 or hit > remaining:
            return True
        body = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom[0]])) or ""
        if not body.startswith(ROBOT_BODY_PREFIXES) and traveled + hit > NEAR_CONTACT_M:
            return False  # something of the kitchen, not the object being touched
        traveled += hit + 1e-3
        start, remaining = start + (hit + 1e-3) * toward_camera, remaining - hit - 1e-3
    return True


def _aim_free_camera(env, drawing: draw.Drawing, approach: np.ndarray, picture: dict) -> None:
    """Point robosuite's free camera at the contact point, from the first side (of `azimuth_offsets_deg`, around the
    approach direction, at each of `elevations_deg`) whose line of sight the kitchen does not block."""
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


def render(env, step: int, episode: dict, drawing: draw.Drawing | None, camera: str | None, size: tuple[int, int]):
    """One RGB still (H, W, 3, upright) of the recorded state `step` with the labels drawn into the scene; `camera` is a
    camera name, or None for the free camera aimed beforehand. Needs `make_env(offscreen=True)`."""
    rc.set_state(env, episode["states"][step])
    with scene_additions(drawing):
        return env.sim.render(width=size[0], height=size[1], camera_name=camera)[::-1].copy()


def caption(image: np.ndarray, text: str) -> np.ndarray:
    strip = np.full((26, image.shape[1], 3), 255, np.uint8)
    cv2.putText(strip, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (20, 20, 20), 1, cv2.LINE_AA)
    return np.concatenate([strip, image], axis=0)


def touch_still(env, episode: dict, drawing: draw.Drawing, picture: dict, title: str) -> np.ndarray:
    """Close-up of the touch with the labels, and the task's left camera next to it."""
    size = tuple(int(v) for v in picture["size"])
    approach = np.asarray(drawing.lines[1].end) - np.asarray(drawing.lines[1].start)
    _aim_free_camera(env, drawing, approach, picture)
    close = render(env, drawing.step, episode, drawing, None, size)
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
        _aim_free_camera(env, drawing, approach, picture)
        still = render(env, step, episode, drawing, None, size)
        panels.append(caption(still, f"step {step} ({offset:+d} from the touch)"))
    return caption(np.concatenate(panels, axis=1), title)
