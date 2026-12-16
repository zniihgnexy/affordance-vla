"""Review of 14 - 20 Dec 2026 (AFFO-86), part B: sections 4 (S6-3), 5 (S6-2), 6 (map reports), 7 (compute), 8 (results table), 9 (open questions)."""

from weekly_2026_12_14_common import MAP, REC, W14, fig, foot, head, points


def s63_cells(md, code) -> None:
    head(
        md,
        "4",
        "S6-3: integration branch",
        "AFFO-85",
        "Can the code of stages 2-5 live in one branch that passes the tests and reproduces the reported numbers?",
        "none (code, not a link)",
    )
    fig(md, code, W14 + "fig_4_1_merge.png", "Look at the two arrows: ten code branches reach the new branch through only two tips, so no code file had to be edited by hand.", 1100)
    points(
        md,
        "**Ten code branches in one:** `affo-73` (contains affo-20, 55, 59, 60, 63, 65, 66, 71) and `affo-72` merged into `agent/vla-engineer/affo-85`; **+320 files**, no code dropped.",
        "**Tests:** server **1066 passed / 3 skipped**, Mac **1057 / 6**, ruff clean.",
        "**Reproduction:** the S5 numbers re-derived from the files in git, **18 / 18** checks equal; route B predictions on the 120 benchmark frames **120 / 120** byte-identical.",
        "**Not in `main`:** it waits for approval 9 (AFFO-84). The closed-loop episodes themselves were not rerun (GPU and simulator).",
    )
    foot(
        md,
        "`EXPERIMENTS.md` section 34 (VLA Lead acceptance 14 Dec at `ad63b94`)",
        REC + "2026-12-14_*S6-3*.md",
    )


def s62_cells(md, code) -> None:
    head(
        md,
        "5",
        "S6-2: direction ablation (pending)",
        "AFFO-83",
        "Does the policy use the plan's direction, or only its position?",
        "plan -> action",
    )
    fig(
        md,
        code,
        W14 + "fig_5_1_edit.png",
        "Illustration of the edit, not a result. Look at the dashed arrow in panel B: turning about the vertical axis barely moves an approach that is almost vertical (14°), "
        "but turns the closing line by 90°. Drawn from the true plan of example #000 and its K-GT gripper path.",
    )
    points(
        md,
        "**Pre-registered rule** (commit `0ab0f06`, 14 Dec 16:16 UTC, before the first GPU job): 'used' if turning the direction by 90° (**D-wrong**) changes the closing-line error by ≥ 15° "
        "or the success rate by ≥ 10 points, with a paired interval that excludes 0; 'not used' if both direction errors change by < 5° (interval within ±10°) and the success interval contains 0; otherwise 'weak'.",
        "**Done:** a 4-episode trial (**0.183 GPU h**, plan audit passed); the D-wrong evaluation was at **112 / 120** episodes at 15 Dec 10:59 UTC.",
        "**Result: pending.** The server has been unreachable since 15 Dec 11:17 UTC, so the finished run cannot be read; D-none has not been started. Nothing is reported for either group.",
    )
    foot(
        md,
        "AFFO-83 description and comments; `0ab0f06` on `agent/vla-engineer/affo-83` (the edit function is written out in `scripts/report/weekly_2026_12_14_edit_fig.py`, no code of that branch is merged)",
        "no record yet; `EXPERIMENTS.md` section 33 is reserved for it",
    )


def maps_cells(md, code) -> None:
    head(
        md,
        "6",
        "Affordance-map reports",
        "AFFO-79, AFFO-81",
        "Is the map useful outside this project: where do people grasp a mug, and does a rim template work in the simulator?",
        "map across objects and locations",
    )
    fig(
        md,
        code,
        MAP + "fig6_handle_contacts.png",
        "Look at the colour of the dots: the demonstrated handle grasps (circles) sit in the lower, teal part of the handle; the crosses are grasps on the cup wall.",
        1100,
    )
    fig(
        md,
        code,
        MAP + "fig10_sim_grasps.png",
        "Look at the fingertips (red dots) on the rim wall in all five mug shapes: one success per shape, picked by a rule, not by looks.",
        1100,
    )
    points(
        md,
        "**Handle grasp:** of **103** demonstrated grasps on 12 mugs, **75** are on the handle; **80 %** (60 of 75) in its lower half, median position **39 %** of the handle height.",
        "**Rim from depth:** rim height error median **0.02 cm**, radius error median **0.06-0.08 cm** (tall-thin 59 and seen 60 frames with a fit).",
        "**Rim grasp in the simulator:** **131 / 240** successes; per shape (each of 48) seen 25, tall_thin 33, short_wide 23, tall_wide 24, short_thin 26. 47 attempts slipped; why was not analysed.",
        "**Drawer handle:** the category map lands on the handle 0.345 of the time on held-out drawers, **not a pass**; the mug handle lands 0.944 on the five transfer mugs.",
    )
    foot(
        md,
        "`report/media/affordance_map_report/numbers.json` and `EXPERIMENTS.md` sections 31 and 35 (rim simulation configuration committed before the registered run; 12 pilot attempts disclosed there)",
        "`report/2026-12-14_affordance_map_report.ipynb` (full report, 13 sections)",
    )


def compute_cells(md) -> None:
    head(md, "7", "Compute and infrastructure", "AFFO-83, AFFO-81", "What did the week cost, and what did the outages block?")
    md(r"""
| Item | This week |
|---|---|
| GPU, S6-2 trial (4 episodes) | **0.183 h** |
| GPU, S6-2 D-wrong evaluation | about 0.85 h expected from S5-4's 120-episode run (**estimate, not confirmed**: the job could not be read) |
| GPU, everything else (S6-1, S6-3, reports) | 0 h (CPU only) |
| S6-2 cap | 2.0 GPU h |
| CPU, rim simulation (AFFO-81) | 240 attempts, 12 processes, 34 min |
| Server outage 1 | 11 Dec 22:30 → 14 Dec 12:19 UTC (about 62 h) |
| Server outage 2 | 14 Dec 14:50 → 15:00 (10 min) |
| Server outage 3 | 14 Dec 16:31 → 15 Dec 10:12 (about 18 h) |
| Server outage 4 | 15 Dec 11:17 → still down on 16 Dec 10:31 (more than 23 h) |
| What it blocked | S6-2: D-wrong result unread, D-none not started; merging S6-1 and S6-2 into the integration branch waits for S6-2 |
""")
    foot(md, "queue `status.tsv` as quoted in AFFO-83 comments and `docs/HANDOVER.md` version 83; `EXPERIMENTS.md` section 35")


def table_cells(md) -> None:
    head(md, "8", "Results table", "AFFO-73, 79, 81, 82, 83, 85", "What did each experiment of the week find against its line?")
    md(r"""
| Experiment | Link tested | Metric | Result [95 %] | Line | Verdict |
|---|---|---|---|---|---|
| S5-4 route B in the loop (AFFO-73) | plan → outcome | successes of 60, tall-thin; paired difference | K-Pred-Reg 9; − K-Pred **+10.0 [+1.7, +20.0]**; − K-GT +3.3 [−5.0, +13.3] | retained gain ≥ 0.5 | cannot be judged: K-GT − C0 is only +1.7 |
| Stages 1-5 synthesis (AFFO-49) | whole chain | K-GT − C0, tall-thin | **+1.7 [−6.7, +10.0]** | ≥ +10 | **not passed** (all three lines) |
| S6-1 truth repair (AFFO-82) | map readout | route B hit / offset / wrong, tall-thin | 41 / 17 / 2 → **52 / 6 / 2** (86.7 % hit) | hit ≥ 50 %, wrong ≤ 10 % | passed before and after; the repair changes the truth, not the verdict |
| S6-2 direction ablation (AFFO-83) | plan → action | closing-line error, success | none | ≥ 15° or ≥ 10 points | **pending** |
| S6-3 integration (AFFO-85) | none | S5 checks equal; tests | **18 / 18**; 1066 / 3 server, 1057 / 6 Mac | all equal | accepted, no line |
| Handle grasp (AFFO-81) | map → plan | grasps on the handle | 75 of 103 (80 % of those in the lower half) | none | descriptive |
| Rim grasp, simulator (AFFO-81) | plan → outcome | successes | **131 / 240** | none | descriptive |
| Drawer handle, category map (AFFO-79) | map | landing on the handle | **0.345** | the S4-1 transfer line (mug passed, drawer did not) | **not passed** |
""")
    foot(md, "the records and `EXPERIMENTS.md` sections cited in sections 1 to 6")


def next_cells(md) -> None:
    head(md, "9", "Open questions for the next two weeks", "all of the above", "What is undecided? (Questions only; no decision is taken here.)")
    points(
        md,
        "**After S6-2 returns:** if the direction is not used, what is next: train the policy to use it, or drop direction from the plan? (section 5; AFFO-83)",
        "**Approval 9:** does the integration branch go into `main`? (section 4; AFFO-84)",
        "**Statistical power:** one training seed and 60 episodes per cell cannot exclude effects of 10 points or less. (`EXPERIMENTS.md` section 30; AFFO-73)",
        "**One platform only:** the evidence is mug × handle; the drawer did not pass the S4-0 gate (+13.3 [−1.7, +28.3]). Can the rim grasp (131 / 240) be a second task on the mug? (AFFO-62, AFFO-81)",
        "**The base is better than the fine-tuned groups:** all four 4000-step groups are below the 48000-step base (seen mug: base 34 against 22 for the best group). (AFFO-62, AFFO-66)",
        "**Confounded gain:** K-GT − C0 mixes the effect of the plan with the extra counterfactual episodes K-GT was trained on. (AFFO-66)",
        "**S6-1 limit:** the closed loop was not rerun on the repaired truth, and 86.7 % is not independent evidence. (AFFO-82)",
    )
    foot(md, "the records named in each point")
