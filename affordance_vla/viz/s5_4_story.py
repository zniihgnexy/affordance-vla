"""S5-4 review: ONE episode told in four large figures (review standard v1.1, AFFO-73; Mac, matplotlib only).

  map_figure     1  the map: route B's carried score on the registered mug (both views and from above), the 2D head's dense map (both
                    views: score, closing line, approach, contact depth, confidence; predicted over true), at the episode start.
  record_figure  2  decoding and record -> plan: the selected contact of each head on both views, contact and directions in 3D (truth,
                    K-Pred, K-Pred-Reg), the record -> plan table.
  action_figure  3  actions: the gripper path of every group in ONE 3D view, the distance to the true contact over time (all groups in
                    one panel), the gripper opening, the action chunks of K-Pred-Reg.
  result_figure  4  result: four key frames per group, with the verdict, the class and the numbers.

Groups are overlaid, not placed side by side. A panel that cannot be drawn is not drawn; `missing(...)` lists what is absent and why, for the
caption (standard v1.1, point 3). Colours: truth green, plan given blue (K-GT), K-Pred red, K-Pred-Reg purple, C0 grey, executed path orange
in the key frames, fields filled by the simulator on a yellow ground.
"""

from affordance_vla.viz.s5_4_story_base import COLOURS, NAMES, ORDER, Story, base_frame
from affordance_vla.viz.s5_4_story_outcome import (
    action_figure,
    handle_figure,
    missing,
    numbers_table,
    result_figure,
    story_numbers,
)
from affordance_vla.viz.s5_4_story_record import map_figure, record_figure

__all__ = [
    "COLOURS",
    "NAMES",
    "ORDER",
    "Story",
    "base_frame",
    "action_figure",
    "handle_figure",
    "map_figure",
    "missing",
    "numbers_table",
    "record_figure",
    "result_figure",
    "story_numbers",
]
