"""English review of 7 - 13 Dec 2026 (AFFO-76), part C: sections 10 - 14 (route B, route A, S5-4, results table, next)."""

from weekly_2026_12_07_en_common import EXP, REC, figure, figure3d, foot, head, points


def s5_2_cells(md, code) -> None:
    head(
        md,
        "10",
        "S5-2, route B: register the category map on the depth cloud",
        "AFFO-71",
        "Can the category map be put on the observed mug from the depth maps alone, without learning?",
        "image -> map",
    )
    figure3d(code, "T3.route_b_figure()", "fig_10a_route_b.png")
    figure(code, "fig_s5_2.png")
    points(
        md,
        "B-geo reads only the two depth maps and the cameras: it fits the mug body (blue cylinder), finds the handle direction and reads the category map's handle peak. On the example: **hit, 0.9 cm** (B-oracle 1.5 cm).",
        "On the 60 tall-thin benchmark frames: **41 hits / 17 offset / 2 wrong** (3 cm hit 68.3 %), the S3-2 head 0 / 25 / 35; paired difference **+68.3 points [+56.7, +80.0]**. The line (hit ≥ 50 %, wrong ≤ 10 %) is met. Seen mug: 44 / 15 / 1 against 1 / 28 / 31.",
        "Limits: offline only, simulated depth without noise; 120 frames read blind; on development frames the hit rate was 82.5 %, so 68.3 % on the benchmark is the honest figure. 32 of the 35 non-hits are a correct body with the read point 3 to 6 cm off the truth; whether the tall-thin truth points lie on the handle has not been checked.",
    )
    foot(
        md,
        REC + "2026-12-10_*S5-2*.md (60 frames per cell, benchmark aa026a8, recomputed at acceptance)",
        EXP + "2026-12-10_s5_2_category_reg.ipynb",
    )


def s5_3_cells(md, code) -> None:
    head(
        md,
        "11",
        "S5-3, route A: a map head on the point cloud",
        "AFFO-72",
        "Can a head trained on the lifted points predict the map directly, better than on the image?",
        "image -> map",
    )
    figure3d(code, "T3.route_a_figure()", "fig_11a_route_a.png")
    figure(code, "fig_s5_3.png")
    points(
        md,
        "On the example the score is diffuse around the mug; its highest point (0.27) is 2.5 cm from the true contact but below the 0.30 candidate threshold, so **the frame has no record**.",
        "On the 60 tall-thin frames the main model has **5 hits / 7 offset / 48 wrong** (hit 8.3 %, wrong 80 %); the no-VLM and main-frames-only ablations 9 / 11 / 40 and 14 / 21 / 25 (21 frames without an answer). **The line is not met** by any of them.",
        "In 46 of 60 tall-thin frames no candidate lies within 10 cm of the truth (the peaks are on the table edge or the robot base), so the failure is the score map, not the decoder. Paired against the S3-2 head: +8.3 points [+1.7, +15.0].",
    )
    foot(
        md,
        REC
        + "2026-12-11_*S5-3*.md (one training seed per variant, GPU 1.72 h of 2.1 h approved; the example's raw scores are the stored `outputs/pointmap_main` file)",
        EXP + "2026-12-11_s5_3_point_head.ipynb",
    )


def s5_4_cells(md, code) -> None:
    head(
        md,
        "12",
        "S5-4: route B in the closed loop",
        "AFFO-73",
        "Does the map from route B, put into the K-GT policy, change the closed-loop success?",
        "image -> map -> action, end to end",
    )
    code('display(Image(filename=str(ROOT / "report/media/s5_4_kpred_routes/story/action.jpg"), width=1100))')
    points(
        md,
        "The figure is tall-thin episode #11 (seed 270172893), not #0: on #0 every group fails, so #11 was picked after the results to show four different outcomes. "
        "Gripper paths of four groups in one 3D view, distance to the true contact and gripper opening over time. Route B's record is 1.0 cm from the truth (2D head 10.7 cm); "
        "K-Pred-Reg and K-GT nearly coincide up to the grasp (closest 2.2 and 1.7 cm), then K-GT lets go at step 340 and succeeds, K-Pred-Reg holds to step 562 and fails. "
        "On #0 route B reads 0.9 cm off and the first contact is 3.6 cm away, and the episode fails like all the others.",
        "Successes out of 60 (seen / tall-thin): C0 22 / 6, I-GT 13 / 9, K-GT 18 / 7, K-Pred (2D head) 7 / 3, **K-Pred-Reg 18 / 9**. "
        "Tall-thin, paired: K-Pred-Reg − K-Pred **+10.0 points [+1.7, +20.0]**, − C0 +5.0 [−5.0, +15.0], − K-GT +3.3 [−5.0, +13.3]. "
        "So route B's plans do as well as the true plan, and the 2D head's loss of S5-1 is gone.",
        "The retained-gain line (≥ 0.5 of K-GT − C0) cannot be judged: K-GT is only +1.7 points above C0 on tall-thin and below it on seen. "
        "Tall-thin attribution of K-Pred-Reg: record off 19, not followed 4, followed but failed 31, success 6, so the episodes still fail after contact.",
        "The truth check asked in S5-2: in 12 of route B's 17 offset reads on tall-thin, the true contact lies on the body wall (0.1 - 0.5 cm outside the body circle, "
        "1.9 - 3.2 cm from the handle), not on the handle, while route B reads the handle. The benchmark truth therefore overstates route B's error there; it was not corrected.",
    )
    foot(
        md,
        REC
        + "2026-12-14_*S5-4*.md (60 paired episodes per cell, the other four groups are AFFO-66's, recomputed at acceptance; GPU 1.03 h of 2.5 h)",
        EXP + "2026-12-14_s5_4_kpred_routes.ipynb",
    )


TABLE = """
| Experiment | Link tested | Metric | Result [95 %] | Registered line | Verdict |
|---|---|---|---|---|---|
| S1-1 AFFO-52 | map to record | decode error of the stored map | median 0.57 cm, 87 % within 3 cm (618 targets) | none (diagnostic) | format keeps the contact; closing line needs the 3D layer |
| S1-2 AFFO-53 | plan to action | open-loop gain γ | R1 0.04; R2 0.56 [0.44, 0.67]; R3 0.35 [0.27, 0.42] | none | weak, not tied to real targets |
| S2-1 AFFO-54 | image to map | 3 cm hit rate | 16.0 % (46.9 % with true depth) | dense better than both heads by 10 points | **not passed** (grid +9.8 [7.1, 12.4]) |
| S2-2 AFFO-55 | plan to policy | γ / displacement f | FiLM 0.49 [0.43, 0.55] / 0.65 [0.52, 0.82] | none (selection) | FiLM chosen |
| S3-1 AFFO-59 | plan to action | share of change realised | position +0.49; approach −0.06, closing 0.00, motion +0.01 | none | only the position is used |
| S3-2 AFFO-60/65 | image to action | closed-loop success | 17/80 against 40/80 with the true plan | none | loss is at the map (14/80 right contact) |
| S4-0 AFFO-62 | test set | base success drop | tall-thin +28.3 [+15.0, +41.7]; drawer +13.3 [−1.7, +28.3] | ≥ 15 points, interval above 0, both platforms | **not passed** |
| S4-1 AFFO-63 | labels | landing rate | mug 0.944; drawer 0.345 | ≥ 0.8 and closing median ≤ 20 deg | mug passed, drawer not |
| S5-1 AFFO-66 | end to end | K-GT − C0 success, tall-thin | +1.7 points [−6.7, +10.0] | ≥ +10 and interval above 0 (and two more) | **not met** (3 of 3 lines) |
| S5-2 AFFO-71 | image to map, route B | 3 cm hit / wrong target | 41/60 (68.3 %) / 2/60 | hit ≥ 50 %, wrong ≤ 10 % | **passed** |
| S5-3 AFFO-72 | image to map, route A | 3 cm hit / wrong target | 5/60 (8.3 %) / 48/60 (80 %) | same | **not passed** |
| S5-4 AFFO-73 | route B in the loop | success, tall-thin; retained gain | 9/60 (K-GT 7, C0 6); vs 2D head +10.0 [+1.7, +20.0]; retained 3.0 [−0.5, 7.0] | retained ≥ 0.5 | **cannot be judged** (K-GT − C0 only +1.7) |
"""


def table_cells(md) -> None:
    head(
        md,
        "13",
        "Results table",
        "all tasks of the week",
        "What was tested, what came out, and was the registered line met?",
    )
    md(TABLE)
    foot(
        md,
        "the records named in sections 1 - 12; intervals as in the records (bootstrap over episodes or frames, 10000 draws, except Wilson in the drawings)",
    )


def next_cells(md) -> None:
    head(
        md,
        "14",
        "What has to be decided next",
        "AFFO-68, approval 6",
        "What does stage 5 allow us to write, and what do we do next?",
    )
    md(
        """
AFFO-73 is accepted (14 Dec), so approval 6 (AFFO-68) is open. The project lead decides three things there:

1. **Do we write a main conclusion?** The lines are K-GT ≥ C0 + 10 points with an interval above 0 (not met: +1.7 [−6.7, +10.0]); K-GT better than I-GT (not met: −3.3 [−10.0, +3.3]); a predicted map keeps half of the K-GT gain (2D head −3.0; route B 3.0 [−0.5, 7.0], not judgeable). Options: write what holds, or first add runs (a second seed for K-GT and C0, about 6 GPU hours; K-GT without the counterfactuals, about 3 GPU hours).
2. **The map heads.** Route A failed offline; route B matches the true plan in the closed loop. Options: keep route B as the map, fix the benchmark truth on tall-thin mugs.
3. **What next?** Candidates: what happens after contact (the plan's direction is not used); merge the code of the stage-5 branches into `main` (with AFFO-20); a second platform.

**Checked on 14 Dec:** the tall-thin truth points about 50 deg round the body from route B's read lie on the body wall, not on the handle (section 12); the S5-1 tall-thin plans use the same labels.
"""
    )
