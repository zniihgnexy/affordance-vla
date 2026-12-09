"""Side-by-side video of recorded S4-0 episodes (AFFO-62): the same seed in two cells, with the overlays of the gallery.

Frames come from the recorded left / right camera video; no simulator runs. A shorter episode holds its last frame.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from affordance_vla.analysis.s4_0_draw import Episode, label_of

SCALE = 2
FPS = 10


def _line(draw, points: np.ndarray, fill, width: int) -> None:
    pts = [tuple(float(v) * SCALE for v in p) for p in points if np.all(np.isfinite(p))]
    if len(pts) > 1:
        draw.line(pts, fill=fill, width=width)


def _dot(draw, point: np.ndarray, fill, radius: int) -> None:
    x, y = (float(v) * SCALE for v in point)
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill, outline=(0, 0, 0))


def draw_frame(episode: Episode, camera: str, step: int, failure: str | None, chunk: bool = True,
               green: bool = True):
    """One annotated frame (PIL image) of the episode at the recorded frame nearest to `step`."""
    from PIL import Image, ImageDraw

    over = episode.overlay(camera, step)
    image = Image.fromarray(over["image"]).resize((256 * SCALE, 256 * SCALE), Image.BILINEAR)
    draw = ImageDraw.Draw(image)
    _line(draw, over["past"], (255, 127, 14) if green else (0, 255, 255), 3)
    if chunk and over["chunk"] is not None:
        _line(draw, over["chunk"], (31, 119, 180), 3)
    _dot(draw, over["part"], (44, 160, 44) if green else (255, 255, 0), 7)
    _dot(draw, over["gripper"], (255, 127, 14) if green else (0, 255, 255), 5)
    draw.rectangle((0, 0, 256 * SCALE, 30), fill=(255, 255, 255))
    draw.text((4, 3), label_of(episode, failure).replace("\n", "  "), fill=(0, 0, 0))
    draw.text((4, 16), f"step {over['step']}", fill=(0, 0, 0))
    return image


def side_by_side(episodes: list[tuple[Episode, str | None]], out: Path, camera: str = "left") -> Path:
    """Write the episodes next to each other (left to right in the order given) as an mp4."""
    import imageio.v2 as imageio

    longest = max(len(e.track["frame_step"]) for e, _ in episodes)
    writer = imageio.get_writer(Path(out), fps=FPS, codec="libx264", quality=7)
    try:
        for f in range(longest):
            tiles = []
            for episode, failure in episodes:
                steps = episode.track["frame_step"]
                tiles.append(np.asarray(draw_frame(episode, camera, int(steps[min(f, len(steps) - 1)]), failure)))
            writer.append_data(np.concatenate(tiles, axis=1))
    finally:
        writer.close()
    return Path(out)


MAX_SECONDS = 20
TILE = 384  # pixels per camera in the page videos
MAX_MEGABYTES = 5


def episode_video(episode: Episode, failure: str | None, out: Path) -> Path:
    """Both cameras side by side, sped up to at most MAX_SECONDS: part (green star), executed gripper path (orange).

    The standard's heat map and plan contact are not drawn: the base policy has neither (said on the first frame).
    """
    import imageio.v2 as imageio

    steps = episode.track["frame_step"]
    stride = max(1, int(np.ceil(len(steps) / (MAX_SECONDS * FPS))))
    writer = imageio.get_writer(Path(out), fps=FPS, codec="libx264", quality=5)
    try:
        for f in range(0, len(steps), stride):
            tiles = [np.asarray(draw_frame(episode, camera, int(steps[f]), failure, chunk=False, green=True)
                                .resize((TILE, TILE))) for camera in ("left", "right")]
            writer.append_data(np.concatenate(tiles, axis=1))
    finally:
        writer.close()
    if Path(out).stat().st_size > MAX_MEGABYTES * 1_000_000:
        raise ValueError(f"{out} is over {MAX_MEGABYTES} MB")
    return Path(out)
