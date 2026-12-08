"""Overlays: draw a map, its peaks, the decoded closing lines and approach arrows, and the truth, on the camera image.

OpenCV is imported inside the functions, so importing the package does not need it.
"""

from __future__ import annotations

import numpy as np

from affordance_vla.affordance.decode import Candidate
from affordance_vla.affordance.lift import project
from affordance_vla.affordance.schema import IGNORE, Camera, ViewMap

PRED, TRUTH, IGN = (255, 60, 60), (40, 220, 80), (150, 150, 150)  # RGB: decoded, true, ignored cells


def _resize_map(a: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    import cv2

    return cv2.resize(a.astype(np.float32), (size[1], size[0]), interpolation=cv2.INTER_NEAREST)


def heat_layer(rgb: np.ndarray, vm: ViewMap, alpha: float = 0.6, ignore: bool = True) -> np.ndarray:
    """The image with the score map blended in (viridis, only above 0.05) and, grey-hatched, the ignored cells."""
    import cv2

    h, w = rgb.shape[:2]
    score = _resize_map(vm.score, (h, w))
    col = cv2.applyColorMap((255 * np.clip(score, 0, 1)).astype(np.uint8), cv2.COLORMAP_VIRIDIS)[..., ::-1]
    out = rgb.astype(np.float32).copy()
    on = (score > 0.05)[..., None]
    out = np.where(on, (1 - alpha) * out + alpha * col, out)
    if ignore:
        ig = _resize_map((vm.inst == IGNORE).astype(np.float32), (h, w)) > 0.5
        stripes = ((np.add.outer(np.arange(h), np.arange(w)) // 4) % 2 == 0) & ig
        out[stripes] = 0.5 * out[stripes] + 0.5 * np.array(IGN)
    return out.clip(0, 255).astype(np.uint8)


def _line(
    img, camera: Camera, p: np.ndarray, d: np.ndarray, half_m: float, colour, arrow: bool = False, width: int = 2
):
    import cv2

    a, b = (p - half_m * d, p + half_m * d) if not arrow else (p, p + 2 * half_m * d)
    uv, z = project(camera, np.stack([a, b]))
    if np.isfinite(uv).all() and (z > 0).all():
        pa, pb = (tuple(int(v) for v in q) for q in uv)
        (
            cv2.arrowedLine(img, pa, pb, colour, width, cv2.LINE_AA, tipLength=0.3)
            if arrow
            else cv2.line(img, pa, pb, colour, width, cv2.LINE_AA)
        )


def draw_candidate(
    img: np.ndarray, camera: Camera, p, closing, approach, colour, label: str = "", half_m: float = 0.04
) -> None:
    """Contact point (dot), closing line (segment through it, +-half_m) and approach direction (arrow of 2 half_m)."""
    import cv2

    p = np.asarray(p, float)
    uv, z = project(camera, p)
    if not (np.isfinite(uv).all() and z[0] > 0):
        return
    _line(img, camera, p, np.asarray(closing, float), half_m, colour)
    _line(img, camera, p, np.asarray(approach, float), half_m, colour, arrow=True, width=1)
    c = (int(uv[0, 0]), int(uv[0, 1]))
    cv2.circle(img, c, 4, colour, -1, cv2.LINE_AA)
    cv2.circle(img, c, 5, (255, 255, 255), 1, cv2.LINE_AA)
    if label:
        cv2.putText(img, label, (c[0] + 6, c[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colour, 1, cv2.LINE_AA)


def draw_view(
    rgb: np.ndarray,
    vm: ViewMap | None,
    camera: Camera,
    cands: list[Candidate] | None = None,
    truth: list[dict] | None = None,
    title: str = "",
) -> np.ndarray:
    """One overlay: map (if given), decoded candidates in red with their confidence, truth in green. `truth` entries
    are dicts with point, closing, approach (base frame)."""
    import cv2

    img = heat_layer(rgb, vm) if vm is not None else rgb.copy()
    for t in truth or []:
        draw_candidate(img, camera, t["point"], t["closing"], t["approach"], TRUTH)
    for c in cands or []:
        draw_candidate(img, camera, c.point, c.closing, c.approach, PRED, f"{c.confidence:.2f}")
    if title:
        strip = np.full((20, img.shape[1], 3), 255, np.uint8)
        cv2.putText(strip, title, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (20, 20, 20), 1, cv2.LINE_AA)
        img = np.concatenate([strip, img])
    return img
