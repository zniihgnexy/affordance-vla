"""S5-4 review story (standard v1.1, AFFO-73): the episode of every group, colours, names and the caption helpers shared by the figures."""

from __future__ import annotations

import numpy as np

from affordance_vla.plan.rc365_plan import quat_to_mat
from affordance_vla.viz.r0_style import INK, MUTE, TRUTH
from affordance_vla.viz.r2_data import Bundle

COLOURS = {"C0": "#8d8d8d", "K-GT": "#2f5de0", "K-Pred": "#d6432f", "K-Pred-Reg": "#7a3fc0", "truth": TRUTH}
NAMES = {
    "C0": "C0 (no plan)",
    "K-GT": "K-GT (plan = truth)",
    "K-Pred": "K-Pred (2D head)",
    "K-Pred-Reg": "K-Pred-Reg (route B)",
}
ORDER = ("C0", "K-GT", "K-Pred", "K-Pred-Reg")
W_IN = 16.0


class Story:
    """The episode of every group in one cell and index, from the bundle."""

    def __init__(self, bundle: Bundle, cell: str, index: int):
        self.cell, self.index = cell, index
        self.rows = {g: bundle.row(g, cell, index) for g in ORDER if bundle.row(g, cell, index)}
        self.eps = {g: bundle.episode(g, cell, index) for g in self.rows}
        self.eps = {g: e for g, e in self.eps.items() if e is not None}
        self.missing = [f"{g}: no recording of this episode in the bundle" for g in self.rows if g not in self.eps]

    def head(self) -> str:
        r = next(iter(self.rows.values()))
        built = r.get("built") or {}
        parts = [
            f"{self.cell} · index {self.index}",
            f"seed {r['seed']}",
            r["task"],
            built.get("instance"),
            f"layout {r.get('layout_id')} / style {r.get('style_id')}",
        ]
        return " · ".join(str(x) for x in parts if x)


def base_frame(ep, world: np.ndarray) -> np.ndarray:
    rot, pos = quat_to_mat(ep.track["base_rot"][0]), ep.track["base_pos"][0]
    return (np.asarray(world, float) - pos) @ rot


def _tag(ax, text: str, size: float = 10) -> None:
    """A caption inside the axes (overlay axes do not show `set_title`)."""
    ax.text(
        0.015,
        0.985,
        text,
        transform=ax.transAxes,
        fontsize=size,
        va="top",
        color=INK,
        zorder=20,
        bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 1.5},
    )


def _title(fig, text: str, sub: str = "") -> None:
    fig.text(0.012, 0.992, text, fontsize=13, fontweight="bold", va="top", color=INK)
    if sub:
        fig.text(0.012, 0.972, sub, fontsize=8.5, va="top", color=MUTE)
