"""3D view of the interaction sphere of chosen events (AFFO-32): the surface points around the gripper in the gripper
frame (grey: other objects, green: the target; orange: the fingers; magenta: the interaction surface; red: contacts),
three moments per event. The approach direction points down in the picture. Reads the stored events of
scripts/data/rc365_interaction_extract.py; needs matplotlib (the starvla env). CPU only.

  /data/xinyizheng/envs/starvla/bin/python scripts/data/rc365_interaction_view3d.py \\
      --config configs/rc365_interaction/figures.yaml [--set radius=0.05]
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from affordance_vla.config import load_config  # noqa: E402
from affordance_vla.plan import rc365_interaction_features as feat  # noqa: E402
from affordance_vla.plan.rc365_interaction_io import OFFSETS, list_events  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"
GREY, GREEN, ORANGE, MAGENTA, RED = "#9a9a9a", "#1b9e3c", "#f0801e", "#d02aa8", "#d62020"


def flip(p: np.ndarray) -> np.ndarray:
    """Plot coordinates: x closing line, y, and the approach axis pointing down."""
    return np.stack([p[:, 0], p[:, 1], -p[:, 2]], axis=1)


def draw_moment(ax, m: dict, radius: float, title: str) -> None:
    pts, tgt = flip(m["points"].astype(float)), m["is_target"]
    ax.scatter(*pts[~tgt][::3].T, s=1, c=GREY, alpha=0.35, depthshade=False)
    ax.scatter(*pts[tgt][::2].T, s=2, c=GREEN, alpha=0.8, depthshade=False)
    grip = flip(m["grip_points"].astype(float))
    ax.scatter(*grip[m["grip_part"] < 2][::2].T, s=1.5, c=ORANGE, alpha=0.7, depthshade=False)
    if len(m["iface_points"]):
        ax.scatter(*flip(m["iface_points"]).T, s=5, c=MAGENTA, depthshade=False)
    if len(m["contact_pos"]):
        ax.scatter(*flip(m["contact_pos"]).T, s=40, c=RED, marker="x", depthshade=False)
    for axis, colour in zip(np.eye(3), ("#c00000", "#00a000", "#0000c0")):
        a = flip(axis[None] * 0.04)[0]
        ax.plot([0, a[0]], [0, a[1]], [0, a[2]], c=colour, lw=1.5)
    ax.set_xlim(-radius, radius), ax.set_ylim(-radius, radius), ax.set_zlim(-radius, radius)
    ax.set_box_aspect((1, 1, 1)), ax.view_init(elev=18, azim=-58)
    ax.set_title(title, fontsize=8, pad=-2)
    ax.tick_params(labelsize=5, pad=-3)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config if not Path(args.config).is_absolute() else args.config, args.set)
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    folders = cfg["interaction"] if isinstance(cfg["interaction"], list) else [cfg["interaction"]]
    events = {e.name: e for e in list_events([work / f for f in folders])}
    out = REPO / cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    moments, radius = cfg["moments"], cfg["radius"]
    fig = plt.figure(figsize=(3.2 * len(moments), 3.2 * len(cfg["events"])))
    for row, (label, name) in enumerate(cfg["events"].items()):
        arrays = events[name].load()
        for col, k in enumerate(moments):
            ax = fig.add_subplot(len(cfg["events"]), len(moments), row * len(moments) + col + 1, projection="3d")
            m = feat.moment_of(arrays, k)
            draw_moment(ax, m, radius, f"{label}  t0{OFFSETS[k]:+d}  ({len(m['points'])} pts, r={radius * 100:.0f} cm)")
    fig.suptitle(
        "Interaction sphere in the gripper frame: grey = other surfaces, green = target, orange = fingers, "
        "magenta = interaction surface, red x = contacts",
        fontsize=9,
    )
    fig.tight_layout()
    path = out / f"{cfg.get('figure', 'sphere_3d')}_r{int(round(radius * 100)):02d}.png"
    fig.savefig(path, dpi=130)
    print(path)


if __name__ == "__main__":
    main()
