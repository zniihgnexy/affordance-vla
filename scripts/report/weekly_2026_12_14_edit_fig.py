"""Figure 5.1 of the review of 14 - 20 Dec 2026 (AFFO-86): the S6-2 direction edit drawn on the running example. An illustration, not a result.

The plan of K-GT on `M_tall_thin` #000 is the true category plan, which the example's truth record holds: `approach` = the direction the gripper
travels before the contact (`meta.path_base`) and `closing` = the closing line, both in the robot base frame. The edit D-wrong turns both about the
vertical axis by 90 degrees (`edit_plan` of commit `0ab0f06` on `agent/vla-engineer/affo-83`; the same rotation, written out here so that no
code of that branch is merged). The measured angles are printed on the figure. The orange path is the gripper of the K-GT episode (R2 bundle).
"""

from __future__ import annotations

import json
from pathlib import Path

import ex000_data as X
import numpy as np
from ex000_style import CAND, GRIPPER, INK, PLAN, TRUTH, figure, save, sub
from matplotlib.lines import Line2D

R2_TRACK = "report/media/2026-12-11_affordance_R2_review/bundle/episodes/M_tall_thin_000/K-GT/track.npz"
EVENT_STEP = 103  # first close of the K-GT episode (its episode.json / plan_queries.json)
WRONG_DEG = 90.0
HALF = 0.075  # half width (m) of the drawn window


def rot_z(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def plan_fields(root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(contact, approach, closing) of the true plan of example #000, base frame (the base is not turned: yaw 0.0003 rad)."""
    rec = json.loads(str(np.load(root / "report/media/weekly_2026_12_07/example_000/frame_M_tall_thin_000.npz", allow_pickle=True)["truth_record"]))
    g = rec["grasps"][0]
    return np.array(g["point"]), unit(rec["meta"]["path_base"]), unit(g["closing"])


def turned_angles(approach: np.ndarray, closing: np.ndarray) -> dict:
    rot = rot_z(WRONG_DEG)
    a2, c2 = unit(rot @ approach), unit(rot @ closing)
    return {
        "approach": np.degrees(np.arccos(np.clip(approach @ a2, -1, 1))),
        "closing": np.degrees(np.arccos(np.clip(abs(closing @ c2), -1, 1))),
        "a2": a2,
        "c2": c2,
    }


def _panel(ax, ix, iy, names, contact, cloud, path, a, a2, c, c2) -> None:
    sel = lambda v: np.asarray(v)[..., [ix, iy]]  # noqa: E731
    near = (np.abs(cloud - contact) <= 0.11).all(1)
    ax.scatter(*sel(cloud[near]).T, s=3, color=CAND, alpha=0.35, linewidths=0, rasterized=True)
    ax.plot(*sel(path).T, color=GRIPPER, lw=3)
    for vec, ls in ((a, "-"), (a2, (0, (4, 2)))):
        p0 = contact - 0.065 * vec
        ax.annotate("", xy=sel(contact), xytext=sel(p0), arrowprops={"arrowstyle": "-|>", "color": PLAN, "lw": 3, "ls": ls, "mutation_scale": 22})
    for vec, ls in ((c, "-"), (c2, (0, (4, 2)))):
        seg = np.stack([contact - 0.035 * vec, contact + 0.035 * vec])
        ax.plot(*sel(seg).T, color=PLAN, lw=6, ls=ls, alpha=0.55, solid_capstyle="butt")
    ax.plot(*sel(contact), "D", color=TRUTH, mec="black", mew=1.5, ms=11, zorder=5)
    ax.set_xlim(contact[ix] - HALF, contact[ix] + HALF)
    ax.set_ylim(contact[iy] - HALF, contact[iy] + HALF)
    ax.set_aspect("equal")
    ax.set_xlabel(f"{names[0]} (m, robot base frame)")
    ax.set_ylabel(f"{names[1]} (m)")


def edit_figure(out: Path, root: Path) -> Path:
    contact, a, c = plan_fields(root)
    ang = turned_angles(a, c)
    cloud = np.concatenate([X.lift_view(v, True)[0] for v in range(2)])
    track = np.load(root / R2_TRACK)
    path = (track["eef"][: EVENT_STEP + 1] - track["base_pos"][0])[::2]
    fig = figure(7.4)
    ax1, ax2 = fig.add_axes([0.06, 0.2, 0.42, 0.6]), fig.add_axes([0.56, 0.2, 0.42, 0.6])
    _panel(ax1, 0, 1, ("x", "y"), contact, cloud, path, a, ang["a2"], c, ang["c2"])
    _panel(ax2, 0, 2, ("x", "z"), contact, cloud, path, a, ang["a2"], c, ang["c2"])
    ax1.set_title("A  Top view", loc="left", fontsize=13, weight="bold")
    ax2.set_title("B  Side view", loc="left", fontsize=13, weight="bold")
    handles = [
        Line2D([], [], color=PLAN, lw=3, label="plan as trained: approach (arrow) and closing line (bar)"),
        Line2D([], [], color=PLAN, lw=3, ls=(0, (4, 2)), label=f"D-wrong: both turned {WRONG_DEG:.0f} deg about the vertical axis"),
        Line2D([], [], color=GRIPPER, lw=3, label="gripper of the K-GT episode up to its first close"),
        Line2D([], [], marker="D", color=TRUTH, mec="black", lw=0, ms=9, label="true contact"),
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.04, 0.0), ncol=2, frameon=False, fontsize=11.5)
    fig.suptitle("S6-2: what the direction edit does to the plan of the example", x=0.01, ha="left", y=0.975, fontsize=15, weight="bold", color=INK)
    sub(
        fig,
        f"Illustration of the edit, not a result. Turning about the vertical axis turns the closing line by {ang['closing']:.0f} deg but the approach "
        f"by only {ang['approach']:.0f} deg on this frame, because the gripper comes down almost vertically ({np.degrees(np.arcsin(-a[2])):.0f} deg below horizontal).",
        width=120,
    )
    return save(fig, out)


if __name__ == "__main__":
    here = Path(__file__).resolve().parents[2]
    print(edit_figure(here / "report/media/weekly_2026_12_14/fig_5_1_edit.png", here))
