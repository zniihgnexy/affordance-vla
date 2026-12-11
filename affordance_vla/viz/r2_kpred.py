"""R2 review pack: K-Pred's map (panel B) and decoding (panel C); AFFO-66.

The two panels are R0's (`r0_maps_fig`: predicted over true, five columns per view; candidates, selected point and distance to the true
contact), drawn from K-Pred's files of the episode: the frames the head saw, the head's dense output at that read, and the record the
policy was given. The truth is the category-level contact (`s5_1_render_frames.py`), the same the plan oracle uses.
"""

from __future__ import annotations

from affordance_vla.viz.r0_maps_fig import panel_decode as r0_decode
from affordance_vla.viz.r0_maps_fig import panel_map as r0_map
from affordance_vla.viz.r0_style import no_data

MISSING = "no data: K-Pred's frames, map or plan of this episode were not kept in the bundle"


def panel_map(fig, subgrid, ep) -> None:
    k = ep.kpred_episode()
    if k is None:
        no_data(fig.add_subplot(subgrid[:, :]), MISSING, 7)
        return
    r0_map(fig, subgrid, k)


def panel_decode(axes, ep) -> None:
    k = ep.kpred_episode()
    if k is None:
        for ax in axes:
            no_data(ax, MISSING, 7)
        return
    r0_decode(axes, k)
