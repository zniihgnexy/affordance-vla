"""Captions and the appendix text for the images taken from earlier reports and for Figure 10b (affordance-map report, round 2).

The images are cropped by `amap_earlier.py`; every caption starts with "Look at:" and names the report the page comes from.
"""

from __future__ import annotations

EARLIER_DIR = "media/affordance_map_report/earlier"
S41 = "`2026-12-10_s4_1_category_review.ipynb`"
S52 = "`2026-12-10_s5_2_category_reg.ipynb`"


def earlier_captions(v: dict) -> dict[str, str]:
    return {
        "e1_instance_pass_and_fail": f"Look at: two instance pages of the earlier report {S41}, cropped to the 3D row and one label / truth camera group. Top, mug_4, a mug that was not used for the template: "
        "the red label axes and the green demonstrated-truth axes lie close together (label and truth differ by 2.9 cm in the first demonstration; passes). Bottom, the drawer handle CabinetHandle001: the label does not land "
        f"on the truth. For this handle the landing is 0.000 and the closing axis is off by 24.4 deg, so it fails on both; over all held-out drawer handles the landing is {v['drawer_landing']:.3f}. The score, closing line, approach, contact depth and confidence are drawn on the camera images in red (label) and green (truth).",
        "e2_handle_template_on_shapes": f"Look at: the same handle template laid on a normal, a tall thin and a short wide mug (top 3D row of three pages of the earlier report {S41}): in each the red score "
        "sits at the handle and the closing line and approach arrow follow it. The rim template of Figure 8 is the contrast: it moves up and out with the body; this one stays at the handle.",
        "e3_registration_zoom": f"Look at: example #000 of the earlier report {S52}, the fit behind Figure 3: the fitted mug grid and its axes x, y, z on the two zoomed camera images, the top-down fit with the handle ray "
        "(red line; green dot = truth), and on the right the observed points in the category frame with the score at the handle.",
        "e4_new_demonstration_other_mug": f"Look at: a new demonstration on another mug (mug_14) generated from the map, page of the earlier report {S41}. Top row: the original demonstration; second row: the retargeted one "
        "(orange path in the 3D plot = gripper centre; the contact moved by 5.0 cm). It was kept: the task succeeded in the simulator and an exact replay reproduced it.",
        "e5_generation_table": f"Look at: the bold rows (table of the earlier report {S41}): another grasp on the same handle, kept {v['cf_mug'][0]} of {v['cf_mug'][1]} (mug) and {v['cf_drawer'][0]} of {v['cf_drawer'][1]} (drawer); "
        f"another instance, kept {v['swap_mug'][0]} of {v['swap_mug'][1]} (mug) and {v['swap_drawer'][0]} of {v['swap_drawer'][1]} (drawer); the row azimuth_deg=+60 is 0 of 40.",
        "e6_shift_on_the_handle": f"Look at: the grasp moved 1.5 cm along the handle (earlier report {S41}): the orange gripper path ends 2.5 cm from the original contact and this retarget was kept (task succeeded in the simulator).",
        "e7_slide_on_the_drawer": f"Look at: the drawer grasp moved 3 cm along the handle (earlier report {S41}); the contact changes by 4.2 cm and this retarget was kept (task succeeded in the simulator).",
        "e8_turn_60_fails": f"Look at: a failure, kept in on purpose (earlier report {S41}): the grasp turned by +60 deg around the ring. The gripper arrives 4.1 cm and 5.6 deg off and the retarget failed in the simulator; "
        "this turn was kept 0 of 40 times.",
        "e9_drawer_template": f"Look at: the drawer handle template laid on a drawer (top 3D row of a page of the earlier report {S41}): the template is a thin vertical bar and the carried score is a small patch; on held-out "
        f"drawer handles it does not pass (landing {v['drawer_landing']:.3f}).",
    }


def fig10b_caption() -> str:
    return ("Look at: the two red fingertips straddle the purple points, which are the mug's wall within 2 cm of the grasp: the left finger is outside the cup, the right one inside; "
            "the top of the purple points is the rim, the fingertips are at the rim's height.")


def appendix() -> str:
    return f"""
## 13. Appendix: more pages from the earlier reports

Four more pages of the earlier report {S41}, cropped the same way: a grasp moved on the handle, a drawer grasp moved, one failure, and the drawer template. They add no number to the report.

Not included, and why: the learned point-cloud and image heads (their hits are in the summary), closed-loop episodes, policy and training comparisons, and thumbnail grids; none of them is about the map itself.
"""
