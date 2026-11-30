"""Two consistency checks of the Mac simulator against what was recorded: the rendered state against the recorded video
frame (PSNR, same frame; AFFO-10 measured 34-36 dB on the server), and the labels computed here against the server's
extraction (AFFO-15) for the same episode."""

from __future__ import annotations

import numpy as np

from affordance_vla.sim import robocasa365 as rc

LABEL_TOLERANCE = 1e-6  # absolute, for positions in m and unit vectors: the same MuJoCo version should agree to ~1e-9


def render_psnr(env, ds, ep: int, episode: dict, fractions, size: int, cameras) -> dict:
    """Mean PSNR per camera over the chosen frames; the rendered state `t` against the video frame `t` (h264, so the
    comparison is to the compressed frame)."""
    videos = {cam: rc.read_video(ds, cam, ep) for cam in cameras}
    frames = min(len(episode["states"]), *(len(v) for v in videos.values()))
    steps = sorted({min(int(f * (frames - 1)), frames - 1) for f in fractions})
    out = {cam: [] for cam in cameras}
    for t in steps:
        rc.set_state(env, episode["states"][t])
        for cam in cameras:
            out[cam].append(rc.psnr(rc.render_view(env, cam, size)["rgb"], videos[cam][t]))
    return {"steps": steps, **{cam: float(np.mean(v)) for cam, v in out.items()},
            "min": float(min(min(v) for v in out.values())), "mean": float(np.mean([np.mean(v) for v in out.values()]))}


def _flatten(value, prefix=""):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _flatten(v, f"{prefix}{k}.")
    elif isinstance(value, (list, tuple)):
        if value and all(isinstance(v, (int, float, list, tuple)) for v in value):
            yield prefix.rstrip("."), np.asarray(value, dtype=float)
        else:
            for k, v in enumerate(value):
                yield from _flatten(v, f"{prefix}{k}.")
    else:
        yield prefix.rstrip("."), value


def compare_events(mine: dict, server: dict) -> dict:
    """The two episode results field by field: {'identical_structure', 'max_abs_diff', 'worst_field', 'differing',
    'contact_points_max_diff'}. `max_abs_diff` is over every field except the contact points (`...points`, the mean
    of MuJoCo's contact positions, which depend on the MuJoCo version); those are reported on their own. Seconds spent
    and other bookkeeping fields are not compared."""
    skip = {"seconds"}
    a = {k: v for k, v in _flatten(mine) if k not in skip}
    b = {k: v for k, v in _flatten(server) if k not in skip}
    worst, name, contact, differing = 0.0, "", 0.0, []
    for key in sorted(a.keys() & b.keys()):
        x, y = a[key], b[key]
        if isinstance(x, np.ndarray) and isinstance(y, np.ndarray):
            diff = float(np.max(np.abs(x - y))) if x.shape == y.shape else float("inf")
            if key.endswith("points"):
                contact = max(contact, diff)
            elif diff > worst:
                worst, name = diff, key
            if diff > LABEL_TOLERANCE and not key.endswith("points"):
                differing.append(key)
        elif x != y:
            differing.append(key)
    return {"identical_structure": a.keys() == b.keys(), "max_abs_diff": worst, "worst_field": name,
            "differing": differing, "contact_points_max_diff": contact}
