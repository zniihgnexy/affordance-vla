"""R0 review: the fixed colours of the review standard (AFFO-49 comment `01a25b9e`, section 1) and small shared helpers.

Truth green; what the map or model gives red; the plan given to the policy blue; the executed gripper path orange;
candidates that were not selected grey; fields filled from the simulator (not from the map) on a yellow ground.
"""

from __future__ import annotations

import numpy as np

from affordance_vla.viz.style import INK, MUTE, PAPER, TRUTH, setup  # noqa: F401  (re-exported for the review modules)

MODEL, PLAN, PATH, OTHER, GT_FILL = "#d6432f", "#2f5de0", "#f08a14", "#8d8d8d", "#ffe98a"
HIT_COLOR = {"hit": "#1f9d6b", "position off": "#d98a00", "wrong target": "#d6432f", "nothing decoded": OTHER}
VIEW_NAME = ("left view", "right view")
CHECK_CM = (3.0, 10.0)
ARROW_M = 0.05  # every arrow and line of the 3D panel is 5 cm long (review standard, D)


def fmt_vec(v, digits: int = 3) -> str:
    return "—" if v is None else "[" + ", ".join(f"{x:+.{digits}f}" for x in np.asarray(v, float)) + "]"


def no_data(ax, reason: str, fontsize: float = 8.5) -> None:
    """An empty panel with the reason (the review standard: a missing panel says 'no data: why', never vanishes)."""
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(OTHER)
        s.set_linestyle(":")
    ax.text(
        0.5,
        0.5,
        f"no data:\n{reason}",
        ha="center",
        va="center",
        transform=ax.transAxes,
        fontsize=fontsize,
        color=MUTE,
        wrap=True,
    )
