"""R0 review: the thumbnail page of a task, one row per episode, for ALL 80 episodes (the drawn and the not drawn):
the left view with the decoded candidates and the true contact (C), the executed gripper path (F), the four key frames
where the episode kept its states (G) and the result. A row of an episode without states says so (review standard,
section 4: 'every episode can be scanned, not only the picked ones').
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from affordance_vla.affordance.lift import project
from affordance_vla.viz.draw import show_image
from affordance_vla.viz.r0_action import distance_curves
from affordance_vla.viz.r0_data import Bundle, hit_class
from affordance_vla.viz.r0_replay import KEY_EXT, KEY_NAMES
from affordance_vla.viz.r0_style import HIT_COLOR, INK, MUTE, PATH, PLAN, TRUTH, no_data, setup
from affordance_vla.viz.r0_summary import _mark


def fig_task(b: Bundle, task: str, media: Path | None):
    import imageio.v2 as imageio

    setup()
    eps = sorted((e for e in b.episodes() if e.row["task"] == task), key=lambda e: e.row["index"])
    fig = plt.figure(figsize=(15, 1.78 * len(eps) + 0.6))
    g = fig.add_gridspec(
        len(eps),
        8,
        width_ratios=[1, 1, 1, 1, 1, 1, 0.1, 2.4],
        wspace=0.05,
        hspace=0.28,
        left=0.01,
        right=0.99,
        top=1 - 0.5 / (1.78 * len(eps) + 0.6),
        bottom=0.01,
    )
    for r, ep in enumerate(eps):
        a_sel, a_path = fig.add_subplot(g[r, 0]), fig.add_subplot(g[r, 1])
        show_image(a_sel, ep.rgb[0], dim=0.2)
        _mark(a_sel, ep, 0)
        err = ep.errors["contact_cm"]
        a_sel.set_ylabel(
            f"idx {ep.row['index']}\n{ep.row['group'] or '–'}",
            fontsize=8,
            rotation=0,
            labelpad=22,
            va="center",
            fontweight="bold",
        )
        show_image(a_path, ep.rgb[0], dim=0.3)
        for plan, ls in (("map", "-"), ("true", ":")):
            c = distance_curves(ep, plan)
            uv, z = project(ep.cameras[0], ep.to_s21(c["eef"]))
            ok = np.isfinite(uv).all(1) & (z > 0)
            a_path.plot(*uv[ok].T, color=PATH, lw=1.6 if plan == "map" else 0.9, ls=ls)
        for xyz, col in ((ep.truth["point"], TRUTH), (None if ep.selected is None else ep.selected["point"], PLAN)):
            if xyz is not None:
                uv, z = project(ep.cameras[0], xyz)
                if np.isfinite(uv).all() and z[0] > 0:
                    a_path.scatter(*uv[0], s=26, color=col, edgecolors="white", linewidths=0.6, zorder=6)
        for k, name in enumerate(KEY_NAMES):
            ax = fig.add_subplot(g[r, 2 + k])
            f = None if media is None else media / f"{ep.id}_map_key_{name}.{KEY_EXT}"
            if f is not None and f.exists():
                ax.imshow(imageio.imread(f))
                ax.set_xticks([])
                ax.set_yticks([])
            else:
                no_data(ax, "no states" if not ep.row["has_states"] else "not rendered", 6.5)
            if r == 0:
                ax.set_title(name, fontsize=8)
        if r == 0:
            a_sel.set_title("C selected / true", fontsize=8, loc="left")
            a_path.set_title("F path", fontsize=8, loc="left")
        t = fig.add_subplot(g[r, 7])
        t.axis("off")
        res = "SUCCESS" if ep.row["success_map_plan"] else "FAIL"
        t.text(0, 0.95, f"{ep.id}", fontsize=7, va="top", color=MUTE)
        t.text(
            0,
            0.72,
            f"map plan {res}  ·  true plan {'SUCCESS' if ep.row['success_true_plan'] else 'FAIL'}",
            fontsize=8,
            va="top",
            color="#1f9e6e" if ep.row["success_map_plan"] else "#b3261e",
            fontweight="bold",
        )
        t.text(0, 0.50, ep.row["class_label"], fontsize=7.5, va="top", color=INK)
        t.text(
            0,
            0.30,
            "selected: nothing decoded" if err is None else f"selected {err:.1f} cm from true ({hit_class(err)})",
            fontsize=7.5,
            va="top",
            color=HIT_COLOR[hit_class(err)],
        )
        if not ep.row["frame_match"]:
            t.text(0, 0.10, "FRAME MISMATCH", fontsize=8, va="top", color="#b3261e", fontweight="bold")
    fig.suptitle(
        f"{task}: all {len(eps)} episodes   (C: selected red, true green, other candidates grey · F: gripper path orange, dotted = true-plan run)",
        x=0.01,
        y=0.995,
        ha="left",
        fontsize=10,
        fontweight="bold",
        color=INK,
    )
    return fig
