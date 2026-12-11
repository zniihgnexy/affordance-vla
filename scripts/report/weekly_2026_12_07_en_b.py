"""English review of 7 - 13 Dec 2026 (AFFO-76), part B: sections 6 - 9 (S3-2 and R0, S4-0, S4-1, S5-1)."""

from weekly_2026_12_07_en_common import EXP, REC, figure, figure3d, foot, head, points


def s3_2_cells(md, code) -> None:
    head(
        md,
        "6",
        "S3-2 + R0: from the image to the closed loop",
        "AFFO-60, AFFO-65",
        "If the policy gets its plan from the learned map instead of the truth, how much of the gain is left?",
        "image -> map -> record -> plan -> action",
    )
    figure3d(code, "T3.r0_figure()", "fig_6_r0.png")
    points(
        md,
        "Closed loop (80 episodes, all in the denominator): **17/80** with the plan read from the learned map, **40/80** with the true plan on the same seeds; paired difference −0.29 [−0.40, −0.19].",
        "The loss is at the map: only 14 of 80 episodes selected the right contact point (17.5 %), in line with the head's 17.3 % hit rate on unseen kitchens.",
        "The figure is an R0 episode (`CoffeeSetupMug_853650568`; R0 has no tall-thin mug): high-score cells (dark red) are spread over the mug, the table edge and the robot; the selected contact (red X) is 9.9 cm from the truth (green).",
    )
    foot(
        md,
        REC + "2026-12-09_*S3-2*.md; figure drawn from the tracked R0 bundle (`viz3d_review.r0_map_figure`)",
        EXP + "2026-12-09_affordance_R0_review.ipynb",
    )


def s4_0_cells(md, code) -> None:
    head(
        md,
        "7",
        "S4-0: a hard test set for the base policy",
        "AFFO-62",
        "Does the base policy lose success on a new instance of a category it has seen?",
        "input (the test set)",
    )
    figure(code, "fig_s4_0.png")
    points(
        md,
        "Mug platform: the tall-thin mug (the training mug scaled 0.8 x 0.8 x 1.3) takes the base from **34/60 to 17/60**; paired drop **+28.3 points [+15.0, +41.7]**. The short-wide mug and the long-handle mug do not drop.",
        "**The gate was not passed:** it needs a drop of at least 15 points on both platforms; the drawer platform D drops +13.3 [−1.7, +28.3] on held-out handles.",
        "In 42 of the 43 tall-thin failures the gripper came within 5 cm of the mug's centre; the loss is at grasp or carry, not in reaching (inference; the 5 cm test is loose for a mug).",
    )
    foot(
        md,
        REC
        + "2026-12-10_*S4-0*.md (60 paired episodes per cell, base `steps_48000`; the crops are the sample sheet of episode 0)",
        EXP + "2026-12-10_s4_0_failure_gallery.ipynb",
    )


def s4_1_cells(md, code) -> None:
    head(
        md,
        "8",
        "S4-1: category-level labels",
        "AFFO-63",
        "Can one category map, built from other mugs, put the contact on a new mug?",
        "label for new instances",
    )
    figure3d(code, "T3.category_map_figure()", "fig_8_category.png")
    points(
        md,
        "The contacts of the source mugs live in a shared frame (handle along +x). Carrying that map to the example mug puts the label (red) on the lower part of the body, on the handle side, where the true contact (green) is.",
        "Five unseen mugs, 503 demonstrated grasps: **landing rate 0.944** (line 0.8), closing-line median 12.0 deg, label centre 2.3 cm from the grasp centre. Passed.",
        "Drawer handles, 220 touches: **0.345**, not passed. The tall-thin mugs alone land at 0.777, just under the line, so this example is a harder case than the mug average.",
    )
    foot(
        md,
        REC
        + "2026-12-10_*S4-1*.md (section 3.1 and 3.2; the example's label field is drawn from its truth record with the label width of 2 cm)",
        EXP + "2026-12-10_s4_1_category_review.ipynb",
    )


def s5_1_cells(md, code) -> None:
    head(
        md,
        "9",
        "S5-1: the closed loop, four groups",
        "AFFO-66",
        "With the plan given, does the hand go to the right place, and does the task then succeed?",
        "plan -> policy -> action -> outcome",
    )
    md(
        "**9a.** The same seed, four groups: no plan (C0), true plan on the training label (I-GT), true category plan (K-GT), plan from the learned map (K-Pred). Drag to rotate; big dots are the first gripper close."
    )
    figure3d(code, "R2X.r2_paths_figure()", "fig_9a_paths.png")
    md(
        "**9b.** Distance of the gripper to the true contact. All four groups close the gripper 3.6 to 5.2 cm from it, and none succeeds before the time-out."
    )
    figure(code, "fig_9b_distance.png")
    md(
        "**9c.** K-GT at the first close and one second later. Blue: the plan's approach direction, orange: the direction the gripper actually travelled."
    )
    figure(code, "fig_9c_keyframes.png")
    md(
        "**What happened after the contact (read from the track and the frames, K-GT, this episode).** The gripper closed on the handle at step 103; its opening fell from 3.9 cm to 0.5 cm by step 120 and the mug rose 2 cm, "
        "then 7 cm by step 140. The mug was carried about 12 cm forward and released at step ~200; from step 300 it rests 12 cm forward and 5 cm higher than at the start, near the dispenser, while the gripper retreats (53 cm away at step 600). "
        "The episode is still not a success (`first_success_step` empty); why the success test fails is not in the stored data. The approach was 33 deg off the planned one (the median over the 60 episodes is 52 deg)."
    )
    code(
        "display(Video(str(ROOT / 'report/media/2026-12-11_affordance_R2_review/videos/M_tall_thin_000.mp4'), width=1100))"
    )
    md("*Video: the four groups of this episode side by side (R2 review pack).*")
    code("import pandas as pd\npd.DataFrame(V.r2_summary_rows(R2.parent)).set_index('group')")
    points(
        md,
        "Success on `M_tall_thin` (60 episodes each): C0 6, I-GT 9, K-GT 7, K-Pred 3. **K-GT − C0 = +1.7 points [−6.7, +10.0]**, K-GT − I-GT = −3.3 [−10.0, +3.3]: the three registered lines were not met.",
        "The hand does get to the contact: first close within 5 cm in **56/60** episodes with K-GT (C0: 36/60); but **only 7 of those 56** succeed, and the approach direction error stays at **52 deg** (median).",
        "K-Pred's plan has its contact more than 3 cm from the truth in 56/60 episodes (23 offset, 33 wrong target), from a head of the family of section 3; so K-Pred cannot beat K-GT, which itself does not beat C0.",
    )
    foot(
        md,
        REC
        + "2026-12-11_*S5-1*.md and the R2 review summary (`report/media/2026-12-11_affordance_R2_review/summary.json`); the R2 bundle of episode `M_tall_thin_000`; first-close distances are the records' `first_event_distance`",
        EXP + "2026-12-11_affordance_R2_review.ipynb",
    )
