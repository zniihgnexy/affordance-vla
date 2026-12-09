"""AFFO-62: the failure-gallery pages, drawn from a small synthetic recorded episode (no simulator)."""
import json

import numpy as np
import pytest

from affordance_vla.analysis import s4_0_overview_pages as overview
from affordance_vla.analysis.s4_0_draw import Episode
from affordance_vla.analysis.s4_0_pages import attribute, episode_page, header_text
from affordance_vla.analysis.s4_0_video import episode_video

STEPS = 60


def make_episode(folder, closest_cm: float, success: bool, cell: str = "M_tall_thin") -> Episode:
    import imageio.v2 as imageio

    folder.mkdir(parents=True)
    t = np.arange(STEPS + 1)
    eef = np.c_[np.maximum(0.5 - 0.01 * t, closest_cm / 100), np.zeros(STEPS + 1), np.full(STEPS + 1, 1.0)]
    frames = STEPS // 2
    camera = np.tile(np.array([[100.0, 0, 128, 0], [0, 100.0, 128, 0], [0, 0, 1, 0], [0, 0, 0, 1]]), (frames, 1, 1))
    np.savez(folder / "track.npz", eef=eef, opening=np.full(STEPS + 1, 0.04), part=np.c_[np.zeros((STEPS + 1, 2)),
             np.full(STEPS + 1, 1.0), np.tile([0, 0, 0, 1.0], (STEPS + 1, 1))],
             base_pos=np.zeros((STEPS + 1, 3)), base_rot=np.tile([0, 0, 0, 1.0], (STEPS + 1, 1)),
             frame_step=np.arange(frames) * 2, cam_left=camera, cam_right=camera)
    actions = np.random.default_rng(0).normal(size=(8, 16, 12))
    np.savez(folder / "chunks.npz", step=np.arange(0, STEPS, 8), actions=actions)
    (folder / "episode.json").write_text(json.dumps({
        "seed": 5, "success": success, "task": "CoffeeSetupMug", "cell": cell, "index": 3, "lang": "Pick the mug.",
        "built": {"instance": "objaverse/mug/mug_1", "object_scale": [0.8, 0.8, 1.3]}}))
    for name in ("left", "right"):
        writer = imageio.get_writer(folder / f"{name}.mp4", fps=10)
        for k in range(frames):
            writer.append_data(np.full((256, 256, 3), 40 + k, dtype=np.uint8))
        writer.close()
    return Episode(folder)


def row(success: bool) -> dict:
    return {"task": "CoffeeSetupMug", "condition": "M_tall_thin", "index": 3, "success": success,
            "trace": [[0, 0, 0, 0, 0.03], [8, 0, 0, 0, 0.002]]}


def test_attribution_names_the_class_and_the_number(tmp_path):
    far = attribute(make_episode(tmp_path / "far", 12.0, False), row(False))
    near = attribute(make_episode(tmp_path / "near", 2.0, False), row(False))
    win = attribute(make_episode(tmp_path / "win", 2.0, True), row(True))
    assert far["class"] == "action did not follow" and "12.0 cm" in far["why"]
    assert near["class"] == "error after contact" and near["end_class"] == "closed_empty"
    assert win["class"] == "success" and near["first_within_5cm"] is not None


def test_a_page_and_a_video_are_made_and_the_video_is_small(tmp_path):
    episode = make_episode(tmp_path / "e", 3.0, False)
    figure = episode_page(episode, row(False), "steps_48000", "abc1234")
    assert len(figure.axes) >= 11
    text = header_text(episode, row(False), "steps_48000", "abc1234")
    assert "mug_1" in text and "frame_match: n/a" in text and "FAIL" in text and "seed 5" in text
    out = episode_video(episode, "closed_empty", tmp_path / "e.mp4")
    assert out.exists() and out.stat().st_size < 5_000_000


def test_thumbnail_and_summary_pages(tmp_path):
    episode_dir = tmp_path / "M_tall_thin" / "e"
    make_episode(episode_dir, 4.0, True)
    rows = [{**row(True), "gallery": "M_tall_thin/e"}]
    pytest.importorskip("matplotlib")
    figure = overview.thumb_page("M_tall_thin", rows, tmp_path, {("M_tall_thin", 3): "first 2"})
    assert len(figure.axes) == 7
    by_cell = overview.attributions(tmp_path, rows)
    entry = {"n": 1, "wins": 1, "rate": 1.0, "wilson95": [0.2, 1.0],
             "vs_seen": {"pairs": 1, "drop": 0.2, "ci95": [0.1, 0.3]}}
    assert overview.summary_page({"platforms": {"M": {"cells": {"M_tall_thin": entry}}}}, by_cell).axes
