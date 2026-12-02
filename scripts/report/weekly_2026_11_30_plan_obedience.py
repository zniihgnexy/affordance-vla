"""Section of the week-of-2026-11-30 review: step 1 (4b), does the action obey the plan on RoboCasa365 (AFFO-20).

Imported by the weekly build script (one issue assembles the notebook; this file only holds the cells), which owns the
notebook and provides `ROOT`, `Image` and `display`. Every number below is copied from
docs/vla/2026-12-02_VLA_branch_第1步_服从计划.md, which cites the run folders on the NAS. The figures and videos are made
by scripts/rc365/plot_counterfactual_paths.py, draw_plan_check.py, plot_plan_follow.py and render_plan_episode.py from the
real evaluation runs (software rendering); the plan given to a policy is the ground-truth plan built from the simulator
state and pretrain statistics, marked ORACLE; nothing is predicted from the image.
"""

MEDIA = "report/media/weekly_2026_11_30/plan_obedience"


def plan_obedience_cells(md, code) -> None:
    """Figures and videos first, then at most ten lines of conclusions, then commands that can be copied and run."""
    md(r"""
## Step 1 (4b): does the action obey the plan? (AFFO-20, RoboCasa365, QwenOFT, ORACLE plan)

**Pipeline part tested:** the last link only: plan → action. The plan is the ground truth (ORACLE, 21 numbers in the
robot base frame: where to touch, from which side, which way the fingers close, which way the part moves); nothing is
predicted from the image yet. Four fine-tunes of the 48000-step base policy, 12000 steps each, one seed:
**R0** no plan · **R1** plan embedding (route A) · **R2** route A + moved plans · **R3** plan drawn on the images (route D) + moved plans.
""")
    md(r"""
**A moved plan, as a training sample.** Same picture, the contact point is moved 5–12 cm, and the action labels are rewritten
along a path to the new point (first 16 steps of a chunk drawn).
""")
    code(f'Image(filename=str(ROOT / "{MEDIA}/counterfactual_paths.png"), width=1000)')
    md(r"""
**Route D: the plan drawn on the camera images** (red: contact, orange: approach, green: closing line, blue: part motion, purple: turn axis);
the second figure draws a moved plan on the same frames.
""")
    code(f'Image(filename=str(ROOT / "{MEDIA}/plan_drawn_moved.png"), width=700)')
    md(r"""
**Same start, true plan vs plan moved by 10 cm (R2).** The red disc is the contact of the plan the policy was given.
""")
    code(
        "from IPython.display import Video\n"
        f'Video(str(ROOT / "{MEDIA}/R2_OpenDrawer_true_vs_moved.mp4"), embed=True, width=700)'
    )
    code(
        "from IPython.display import Video\n"
        f'Video(str(ROOT / "{MEDIA}/R2_PickPlaceCounterToStove_true_vs_moved.mp4"), embed=True, width=700)'
    )
    code(
        "from IPython.display import Video\n"
        f'Video(str(ROOT / "{MEDIA}/R2_CoffeeSetupMug_true_vs_moved.mp4"), embed=True, width=700)'
    )
    md(r"""
**Does the gripper go where the plan says?** Share of episodes in which, at the first event (gripper closes, or a finger
touches a part), the gripper is within 3 cm (left) or 5 cm (right) of the contact. Blue: true plan, at the true contact;
red: moved plan, at the moved contact (followed the plan); green: moved plan, at the true contact (ignored the plan).
Pooled over 8 tasks × 20 episodes; the denominators are the episodes that had a first event.
""")
    code(f'Image(filename=str(ROOT / "{MEDIA}/reach_rates.png"), width=1000)')
    md(r"""
**Success with the right plan** (8 tasks × 20 episodes, condition A | condition B, one training seed; the 95% interval of each
cell is about ±8 points):

| | R0 no plan | R1 route A | R2 route A + moved plans | R3 route D + moved plans |
| --- | --- | --- | --- | --- |
| A | 76/160 | 78/160 | 80/160 | 76/160 |
| B | 75/160 | 80/160 | **89/160** | 72/160 |

Paired with R0 (same seed and condition): only R2 on B is above the line, 15 episodes only R0, 29 only R2, sign test p = 0.049, +8.7 points
(95%: +0.7 to +16.8). Of the 12 paired comparisons this is the only one of R0 against another model with p < 0.05 (R2 against R3 on B: p = 0.014, R3 lower); no multiple-comparison correction.
TurnOffStove (0/20 for R0) and TurnOnSinkFaucet (8/20) did not move.
""")
    md(r"""
### What we found

- **Moving the plan did not move the action.** Given a plan 10 cm off, the gripper reached the moved contact (3 cm) in 0/140 episodes (R1), 5/110 (R2), 1/114 (R3); within 5 cm: 1/140, 22/110, 5/114. On LIBERO the same idea gave 18/18.
- **R1 ignores the plan completely:** with the moved plan it still reaches the true contact in 85/140 episodes, the same as with the true plan (92/144) and as R0, which has no plan (88/141).
- **R2 is disturbed rather than led:** with a moved plan only 110 of 160 episodes had a first event (132 with the true plan); R3 mostly goes back to the true contact (37/114 within 3 cm, 75/114 within 5 cm), i.e. the dot on the image does not pull it.
- **A right plan raises success only for R2 on B (+14 episodes, p = 0.049)**; R3 is not above R0; failures of grasp tasks are still "the gripper never closed on the object" (R0: open at the end 27, closed on nothing 8). This one-seed result sits at the edge of noise and is not a finding yet.
- **Why the policy does not follow is not tested** (inference: 21 numbers weigh little against the 4B visual features in 12000 steps). Plan quality is also limited: the ground-truth contact is 2–3 cm off the demonstrated one (OpenCabinet 3.3 cm), and only the human demonstrations (about 60% of the mix) carry plans.
""")
    md(r"""
### Run it

The tables and the figure (CPU, seconds, on the server):

```bash
W=/mnt/nas/xinyizheng/affordance_vla
python scripts/rc365/summarise_plan_eval.py --model R0=affo20_R0 --model R1=affo20_R1 --model R2=affo20_R2 \
    --model R3=affo20_R3 --out $W/runs/rc365_plan/eval_tables_all4
python scripts/rc365/plot_plan_follow.py --model R0=affo20_R0 --model R1=affo20_R1 --model R2=affo20_R2 \
    --model R3=affo20_R3 --out report/media/weekly_2026_11_30/plan_obedience
```

One episode in the simulator, the same start given the true plan and the moved plan, rendered from the states the
evaluation saved (CPU, software rendering, about a minute, on the server; the Mac cannot run RoboCasa365 or the policy):

```bash
source envs/server/robocasa365_env.sh
E=$W/runs/robocasa365_eval/affo20_R2_plan_A/states
PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/render_plan_episode.py \
    --states $E/OpenDrawer_A_true_000 --states $E/OpenDrawer_A_moved_000 \
    --label 'R2, true plan' --label 'R2, moved plan (10 cm)' --out /tmp/open_drawer.mp4
```

A new evaluation of one model (GPU, through the shared queue, about 2 hours): `EXPERIMENTS.md`, section 12.
""")
