"""Review of 14 - 20 Dec 2026 (AFFO-86), part A: title, section 0 (the week at a glance), 1 (where we stand), 2 (pipeline map), 3 (S6-1).

One screen per section: question, one or two big figures, two to four points with numbers, a source line and a link. Every number is copied from
the accepted record named in the section's source line. Nothing here is a new experiment.
"""

from weekly_2026_12_14_common import REC, S61, W14, fig, foot, head, points

SYNTHESIS = "report/media/affo49_synthesis/synthesis_stage1_5.png"


def intro_cells(md) -> None:
    md(r"""
# Weekly review, 14 - 20 Dec 2026: stages 1-5 in one page, stage 6 so far

*Meeting version (English), written on Wed 16 Dec for the group meeting and as the base for planning the next two weeks. It covers what is on `main` and in the accepted
records up to 16 Dec 12:00 UTC; the week is not over. Anything not accepted is marked **pending** or **under review**; no result is invented.*

**How to read it.** Each section is one screen: the link of the pipeline it tests, one or two big figures, a few numbers, the source of the numbers.
The running example is the same mug as in the last review, `M_tall_thin` episode 0 (seed 1576144014); where a record uses another frame, the section says so.

**Colours.** truth = green, model = red, plan = blue, actual gripper = orange, candidates = grey.

**Regenerate** (repository root, Mac, env `affordance-vla-sim`; no GPU, no server):
```bash
export PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH PYTHONPATH=$PWD:$PWD/scripts/report
python scripts/report/build_weekly_2026_12_14_figures.py                          # the four figures drawn for this review
python scripts/report/build_weekly_2026_12_14.py report/2026-12-14_weekly_review.ipynb
python -m nbconvert --to notebook --execute --inplace report/2026-12-14_weekly_review.ipynb
python scripts/report/export_weekly_html.py report/2026-12-14_weekly_review.ipynb /tmp/weekly_review_2026-12-14.html   # self-contained HTML
```
""")


def glance_cells(md, code) -> None:
    head(md, "0", "This week at a glance", "AFFO-68 to AFFO-86", "What happened from Monday to Wednesday, and what was out of reach?")
    fig(md, code, W14 + "fig_0_1_timeline.png", "Look at the red bar: the server was unreachable for most of the week, and the S6-2 run stopped at 112 of 120 episodes.")
    points(
        md,
        "**Stages 1-5 closed** on 14 Dec: AFFO-73 (route B in the closed loop) accepted, the claim narrowed (approval 6), the synthesis posted (section 1).",
        "**Stage 6 opened** the same day (approval 8): S6-1 truth repair accepted (section 3), S6-3 integration branch accepted (section 4), S6-2 direction ablation **pending** (section 5).",
        "**Two reports** on the affordance map were accepted (AFFO-79, AFFO-81; section 6).",
        "**The server** has been unreachable four times since 11 Dec; the last time since 15 Dec 11:17 UTC and not back when this was written (section 7).",
    )
    foot(md, "issue timestamps (AFFO-68, 73, 79, 80, 81, 82, 83, 85) and `docs/HANDOVER.md` versions 77-83", "`EXPERIMENTS.md` sections 30-35")


def stand_cells(md, code) -> None:
    head(
        md,
        "1",
        "Where we stand: stages 1-5",
        "AFFO-49",
        "Does a category-level 3D interaction plan raise success on new instances of a category?",
        "the whole chain, input to outcome",
    )
    fig(
        md,
        code,
        SYNTHESIS,
        "Look at panel b: the light bars (first contact within 5 cm of the handle) rise from 36 to 56, the dark bars (success) stay at 6 to 9.",
        1200,
    )
    points(
        md,
        "**The original hypothesis was not supported.** None of the three pre-registered lines passed: K-GT − C0 **+1.7** [−6.7, +10.0] (needs ≥ +10), K-GT − I-GT **−3.3** [−10.0, +3.3] (needs > 0), retained gain **−3.00** (needs ≥ 0.5).",
        "**What the data do support, narrowed to the mug and its handle:** (1) reaching improves, first contact ≤ 5 cm on the tall-thin mug in C0 36/60 → K-GT **56/60**; "
        "(2) the plan read from depth (route B) does as well as the true plan, successes 18 against 18 on the seen mug and 9 against 7 on the tall-thin mug; "
        "(3) success does not improve: of the 56 K-GT episodes that touch the right place only 7 succeed, and the closing-line error is about 21° in C0, I-GT and K-GT.",
        "**Inference, being tested in S6-2:** the policy uses where the plan points but not which way (S3-1: moving the contact position changes the action by 0.49 of what the label asks, turning approach, closing line or motion by 0 to 0.09).",
    )
    md(r"""
| Successes of 60 episodes | seen mug (`M_seen`) | tall-thin mug (`M_tall_thin`) |
|---|---|---|
| C0 (no plan) | 22 | 6 |
| I-GT (true category plan, trained without category labels) | 13 | 9 |
| K-GT (true category plan, trained with category labels and counterfactual episodes) | 18 | 7 |
| K-Pred (plan from the 2D head) | 7 | 3 |
| K-Pred-Reg (plan from route B) | 18 | 9 |
""")
    foot(
        md,
        "`EXPERIMENTS.md` sections 27, 30 (successes, paired differences) and 23b (S3-1); VLA Lead recompute `affo73_accept/recompute73.json`; panel a uses the v2 truth of S6-1 (section 32)",
        REC + "2026-12-14_*S5-4*.md; synthesis: `report/media/affo49_synthesis/`",
    )


def map_cells(md, code) -> None:
    head(
        md,
        "2",
        "Pipeline map",
        "AFFO-82, AFFO-83, AFFO-85",
        "Which link does each stage 6 task test, and where does it stand?",
        "map (S6-1), plan -> action (S6-2), none (S6-3)",
    )
    fig(md, code, W14 + "fig_2_1_pipeline.png", "Look at the colours: S6-1 passed (green), S6-3 is accepted without a line (blue), S6-2 has no result yet (grey).")
    points(
        md,
        "**S6-1** repairs the benchmark's truth point on the tall-thin mug, the map-readout link: route B 41 / 17 / 2 → **52 / 6 / 2** (section 3).",
        "**S6-2** asks the plan → action question left open by section 1: does the policy use the plan's direction? **Pending** (section 5).",
        "**S6-3** tests no link; it puts the stage 2-5 code into one testable branch, not in `main` (section 4).",
    )
    foot(md, "records of S6-1, S6-3; AFFO-83 description for S6-2", "last review's pipeline figure `report/media/weekly_2026_12_07/example_000/figs/fig_0_1_flow.png`")


def s61_cells(md, code) -> None:
    head(
        md,
        "3",
        "S6-1: benchmark truth repair",
        "AFFO-82",
        "Is the benchmark's true contact point on the handle on the tall-thin mug?",
        "map readout scored against the truth",
    )
    fig(
        md,
        code,
        W14 + "fig_3_1_one_frame.png",
        "Look at the red star (old truth) on the cup body and the green diamond (v2 truth) on the handle; panel C shows why: the category field scores the wall 1.00, the handle 0.43. "
        "Frame `M_tall_thin_002`, one of the 15 repaired frames (the example #000 is not among them; its truth is unchanged). Enlarged from 1573 px to 1800 px width.",
    )
    fig(
        md,
        code,
        S61 + "03_scores_old_vs_v2.png",
        "Look at route B (B-geo), second row of the left panel: 41 → 52 hits; every other row is unchanged or nearly so.",
        1200,
    )
    points(
        md,
        "**15 frames repaired** (12 `M_tall_thin`, 3 `M_seen`, from 3 mugs): the old truth is **3.40-3.67 cm** from the handle (independent check; 3.85-4.02 cm by the engineer's finder), the v2 truth **0.02-0.08 cm**.",
        "**Route B** on the tall-thin mug: hit / offset / wrong **41 / 17 / 2 → 52 / 6 / 2** (68.3 % → **86.7 %** within 3 cm). The 2D head (4 / 23 / 33) and route A (5 / 7 / 48) do not change.",
        "**Limit:** 86.7 % measures how well route B registers to the category definition, which v2 is close to; it is not independent evidence, and the closed loop was not rerun.",
    )
    foot(
        md,
        "`EXPERIMENTS.md` section 32 (VLA Lead acceptance 15 Dec, 309 / 309 output files byte-identical; independent plain-numpy check)",
        REC + "2026-12-14_*S6-1*.md; figures `report/media/s6_1_truth_audit/`",
    )
