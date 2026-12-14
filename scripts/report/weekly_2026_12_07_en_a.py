"""English review of 7 - 13 Dec 2026 (AFFO-76), part A: title, section 0 (big picture and the example) and sections 1 - 5.

One screen per section: question, one big figure, 2 - 4 points, source line, link. Every number is copied from the accepted record
named in the section's source line; the figures of the running example (`M_tall_thin` #0) are drawn by `ex000_*.py` from files copied
read-only from the server. Nothing here is a new experiment.
"""

from weekly_2026_12_07_en_common import EXP, REC, figure, figure3d, foot, head, points


def intro_cells(md) -> None:
    md(r"""
# Weekly review, 7 - 13 Dec 2026: the affordance map, from the module to category generalisation

*Meeting version (English, one example told through the whole pipeline). Updated in place on 11 Dec; the section on AFFO-73 (S5-4) filled in on 14 Dec after its acceptance.*

**How to read it.** Every section is one screen: what link of the pipeline it tests, one big figure, a few numbers. The running example is
**one mug**: `M_tall_thin` episode 0 (seed 1576144014, the first tall-thin episode in seed order). Each section shows what that experiment's method
did on this mug; the numbers in the bullets are the full test sets, not the example.

**Colours.** truth = green, model = red, plan = blue, actual gripper = orange, candidates = grey.
**Data of the example** (read-only copies of the server's frame and prediction files, 0.5 MB, in `report/media/weekly_2026_12_07/example_000/`):
benchmark frame `s5_bench_v1/frames/M_tall_thin_000.npz` and its truth file; predictions of the S3-2 head, route B and the truth round trip in `s5_2_reg_v1/preds/`;
route A in `s5_3_point_v1/{preds,outputs}/pointmap_main/`; the closed-loop runs in the tracked R2 bundle. All under `/mnt/nas/xinyizheng/affordance_vla/runs/rc365_category/`.

**Regenerate** (repository root, Mac, env `affordance-vla-sim`; a few minutes, no GPU, no server):
```bash
export PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH PYTHONPATH=$PWD:$PWD/scripts/report
python scripts/report/build_ex000_figures.py                                   # the example's figures (static PNG + checks)
python scripts/report/build_weekly_2026_12_07.py report/2026-12-07_weekly_review.ipynb
python -m nbconvert --to notebook --execute --inplace report/2026-12-07_weekly_review.ipynb
python scripts/report/export_weekly_html.py report/2026-12-07_weekly_review.ipynb /tmp/weekly_review_2026-12-07.html   # self-contained HTML
```
""")


def overview_cells(md, code) -> None:
    head(
        md,
        "0",
        "Big picture",
        "all tasks of the week",
        "What does the pipeline look like, and where did each experiment of the week test it?",
    )
    figure(code, "fig_0_1_flow.png")
    points(
        md,
        "**Claim under test.** A category-level 3D interaction map lets a policy handle new instances of a category, and the plan helps only if the action is trained to obey it.",
        "**What the week found.** The map can be read off depth (route B hits 41/60, S5-2), but the policy does not use the plan's direction (S3-1), "
        "and the first hand contact is close in 56/60 closed-loop episodes yet only 7 of those succeed (S5-1).",
        "**Route B in the closed loop** does as well as the true plan (tall-thin 9/60 against K-GT 7/60, +10 points over the 2D head, S5-4). **Open:** the approval of stage 5 (AFFO-68).",
    )
    md("### The example")
    figure(code, "fig_0_2_scene.png")
    md(r"""
The base policy succeeds 34/60 on the training mug and 17/60 on this mug scaled 0.8 x 0.8 x 1.3 (S4-0). What each method does on this one frame:

| Method (section) | Result on the example |
|---|---|
| Truth map round trip (1) | decodes back to the true contact, **0.4 cm** |
| S3-2 2D head (3, 6) | selected point **6.1 cm** off (on the mug body) |
| Route B, depth registration (10) | **hit, 0.9 cm** |
| Route A, point head (11) | **no candidate** (top score 0.27 < 0.30; its top point is 2.5 cm from the truth) |
| Closed loop (9): distance of the first gripper close to the true contact | C0 5.2 cm, I-GT 3.6 cm, K-GT 3.6 cm, K-Pred 4.8 cm: **all four fail** |
""")
    foot(
        md,
        "benchmark frame aa026a8, S5-2 `preds/` and S5-3 `preds/`, R2 bundle `M_tall_thin_000`; seed order and scale from S4-0",
        REC + "2026-12-10_*S4-0*.md",
    )


def s1_1_cells(md, code) -> None:
    head(
        md,
        "1",
        "S1-1: the map format",
        "AFFO-52",
        "Does the map's storage format (16 px cells, offset, 3D layers, contact depth) lose the contact point?",
        "map -> decoded record",
    )
    figure3d(code, "T3.truth_map_figure()", "fig_1_truth_map.png")
    points(
        md,
        "The truth label is painted on both views, stored as 16 x 16 cells per view with offset and depth, lifted to 3D (red dots) and decoded again: **0.4 cm** from the true contact on this frame.",
        "Over 618 demonstrated targets the same decode has a median error of **0.57 cm** and **87 %** within 3 cm; the closing line is exact only with the 3D direction layer (0.0 deg against 10.6 deg from 2D angle plus depth).",
        "The format is not what limits the later results; the map has to be predicted well.",
    )
    foot(
        md,
        REC
        + "2026-12-08_*S1-1*.md (far frame, `patch16_offset_3d_cd`); the example is repainted with the same code and matches the stored round-trip file to 1e-14",
    )


def s1_2_cells(md, code) -> None:
    head(
        md,
        "2",
        "S1-2: does the existing interface carry the plan?",
        "AFFO-53",
        "If the plan changes, does the action change with it, on the three interfaces we had?",
        "plan -> action",
    )
    figure(code, "fig_s1_2.png")
    points(
        md,
        "R1 ignores the plan (γ = 0.04, flat over training). R2 follows half of a plan change (0.56 [0.44, 0.67]) and R3 a third (0.35 [0.27, 0.42]).",
        "R2 follows a random shift of the same size as well (0.51), and still gives 0.37 with grey images: it follows the size of the change, not a real target.",
        "Only 3 % of R2 episodes reach within 3 cm of a plan moved 10 cm. This is why S2-2 compares other ways of injecting the plan.",
    )
    foot(md, REC + "2026-12-08_*S1-2*.md (Q7, 93 snapshots of 47 episodes, frames in the training set)")


def s2_1_cells(md, code) -> None:
    head(
        md,
        "3",
        "S2-1: reading the map from the image",
        "AFFO-54",
        "How well can a head on frozen VLM features put the contact point on the right place?",
        "image -> map",
    )
    figure(code, "fig_3_head2d.png")
    points(
        md,
        "Best head (dense, 16 x 16): **16.0 %** of contacts within 3 cm, median 4.9 cm; with the true depth swapped in **46.9 %**, so depth is part of the error.",
        "Protocol O line (dense better than both other heads by 10 points): regression +14.8 [12.4, 17.1] passes, grid **+9.8 [7.1, 12.4]** misses by 0.2 points. Not passed.",
        "On the example the S3-2 head (the S2-1 head plus a residual depth) selects a point on the mug body, 6.1 cm from the handle contact; its most confident candidate (0.76) is a cabinet handle.",
    )
    foot(
        md,
        REC
        + "2026-12-09_*S2-1*.md (541 frames of unseen kitchens); the full score map of this frame was not stored, so the figure shows the stored decoded candidates",
        EXP + "2026-12-08_affordance_stage2_viz.ipynb",
    )


def s2_2_cells(md, code) -> None:
    head(
        md,
        "4",
        "S2-2: how to give the plan to the policy",
        "AFFO-55",
        "Which way of injecting the plan makes the policy follow it?",
        "plan -> policy",
    )
    figure(code, "fig_s2_2.png")
    points(
        md,
        "**FiLM** (scale and shift of the action tokens) has the highest open-loop gain, 0.49 [0.43, 0.55], and the highest closed-loop displacement towards a moved plan (f = 0.65 [0.52, 0.82]).",
        "It also reacts: success falls from 40/80 to 9/80 when the plan is moved 10 cm. The additive and drawn plans barely change (31 to 24, 23 to 20), the map token ignores the plan (27 to 29).",
        "But the open-loop gain is the same for a real target and a random shift (0.49 against 0.48): FiLM follows the plan's geometry, not objects. FiLM is the route used in all later experiments.",
    )
    foot(
        md,
        REC
        + "2026-12-09_*S2-2*.md (148 open-loop snapshots of unseen kitchens, 80 closed-loop episodes per bar, 4000 of 12000 steps)",
    )


def s3_1_cells(md, code) -> None:
    head(
        md,
        "5",
        "S3-1: what part of the plan is used",
        "AFFO-59",
        "Of the 21 numbers in the plan, which does the FiLM policy actually use?",
        "plan -> action",
    )
    figure(code, "fig_s3_1.png")
    points(
        md,
        "Moving the contact position changes the action by half of what the label asks (**+0.49**); turning the approach direction, the closing line or the motion changes it by 0 to 9 % (**−0.06, 0.00, +0.01**), the same as a random edit.",
        "The three plan contents (position only, plus approach and closing, all 21 numbers) cannot be told apart in closed loop (success 46 %, 42 %, 50 %; paired intervals contain 0).",
        "The gripper's approach angle error is about 43 deg (median) in all three, also with the full plan. Inference, untested: the plan's direction is not a source of action in this training.",
    )
    foot(md, REC + "2026-12-10_*S3-1*.md (397 single-field snapshots, 4000 steps, one seed)")
