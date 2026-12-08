"""The sweep report on a small synthetic table (AFFO-45): counts, picks and the figure."""

import numpy as np
import pandas as pd

from affordance_vla.analysis import ring_report as rr

NAMES = ["g1", "g2_post_pos", "g2_over"]


def _row(ep, cls="loop", g1=5.0, post=5.0, over=-2.0, over_first="", static=3.0, blocker="door_g1"):
    row = {"episode": ep, "handle_model": f"H{ep % 2}", "handle_class": cls, "handle_length_cm": 16.8,
           "loop_depth_cm": 2.0, "post_spacing_cm": 10.0}
    for name, v in (("g1", g1), ("g2_post_pos", post), ("g2_over", over)):
        row.update({f"{name}_min_cm": v, f"{name}_complete": v > 0, f"{name}_blocker": blocker,
                    f"{name}_first_blocked": "" if v > 0 else (over_first if name == "g2_over" else 0.0),
                    f"{name}_static_min_cm": static, f"{name}_static_blocker": blocker,
                    f"{name}_static_complete": static > 0})
    return row


def _df():
    rows = [
        _row(0, g1=7.0, post=6.0),
        _row(1, g1=4.0, post=3.0, static=0.4, blocker="top_g0"),
        _row(2, over=-1.0, over_first=0.5),  # g2_over blocked part-way
        _row(3, cls="knob"),
    ]
    return pd.DataFrame(rows)


def test_summary_counts_loops_and_candidates():
    s = rr.summarise(_df(), NAMES)
    assert s["scenes"] == 4 and s["loop_scenes"] == 3
    assert s["candidates"]["g1"]["complete"] == 3
    assert s["candidates"]["g2_over"]["blocked_mid_travel"] == 1
    assert s["both_feasible_with_g1"]["g2_post_pos"] == 3


def test_picks_name_the_roles_and_the_most_room():
    picks = {p["role"]: p for p in rr.pick_scenes(_df(), NAMES)}
    assert picks["both_feasible"]["episode"] == 0  # clearance 6.0 is the largest of the minimum over g1 / g2_post
    assert picks["blocked_mid_travel"]["episode"] == 2
    assert picks["tightest_static"]["episode"] == 1


def test_figure_is_written(tmp_path):
    rr.figure(_df(), NAMES, tmp_path / "f.png")
    assert (tmp_path / "f.png").stat().st_size > 1000


def test_geom_kind_drops_the_fixture_prefix():
    assert rr._geom_kind("stack_4_right_group_1_3_door_g2") == "door_g2"
    assert np.isclose(1.0, 1.0)
