"""Sections 0 and 8 of the week-3 review (2026-11-23): the one-page overview, and the timeline, changes and next week.

Imported by build_weekly_2026_11_23.py. Facts: docs/HANDOVER.md (version 30, 30 Nov 2026), whose section 5 holds the
decision table (7A to 13A), and docs/vla/2026-11-25_VLA_branch_Pipeline_v4.md; every number is the one printed in the
section that owns it, which copies it from that task's record. Nothing here is new data. AFFO-20 (plan obedience) is
described, never reported: it has no result yet.
"""


def summary_cells(md) -> None:
    """Section 0: scope, what was done, what was found, what is open, the decisions."""
    md(r"""
## 0 · Summary

**Scope changed (24–25 Nov).** The advisor asked for a VLA that is not limited to one kind of task: it should extend to tasks in indoor rooms and show some video understanding. The project lead picked option 1B (RoboCasa365 kitchens as the main environment, LIBERO kept to connect to earlier results). **Pipeline v4** (approved 25 Nov) adds an understanding part that names the next object to touch, to the v3 core (interaction map, obedient action). On 26 Nov the backbone was fixed (decision 7A): **QwenOFT, one 48 GB card, LoRA on the VLM**.

**What was done this week**

| Section | Work | Kind of evidence |
| --- | --- | --- |
| 1 | Pipeline v4 figure (redrawn for 7A), v3 to v4 changes | design; the understanding part is not built |
| 1b | research proposal | text and two figures made from real pictures of the task records |
| 2 | dataset survey, why RoboCasa365 | literature; nothing downloaded |
| 3 | step 0 ①: carry the mug map to a new mug (AFFO-9) | computed from replayed LIBERO demonstrations; poses and meshes are simulator ground truth, NDF weights are public |
| 4 | step 0 ②: RoboCasa365 on the server (AFFO-10) | real simulator runs (software rendering) and real starVLA jobs |
| 4b | step 1: interaction labels from RoboCasa365 demonstrations (AFFO-15) | computed from 1647 replayed demonstrations, CPU only |
| 4c | step 1: knob direction from the joint, `mug_8` handle (AFFO-18) | same demonstrations, CPU only |
| 4d | step 1: base policy, QwenOFT + LoRA (AFFO-16) | real training (24 h) and 480 simulator episodes per run |
| 4e | step 1: three checks of the base policy (AFFO-19) | real evaluation jobs, 3.5 GPU hours; the part probe reads simulator state only to measure |
| 5 | HOT3D: can human-hand data give our map (AFFO-11) | real motion-capture annotations, no model |
| 6 | survey of affordance-extraction methods | literature; nothing run |
| 6b | seven generalisation references (AFFO-17) | literature, read through a web tool; partly second-hand |

**What we found**

- **Step 0 ①: 1 of 6 groups passes** on the LIBERO mugs. The reason is in the demonstration data (each mug stands in one orientation), not in the transfer code (inference). On RoboCasa365 the problem is gone (4b): demonstrators always take the handle, and the robot's side varies.
- **Step 0 ②: the pipeline works end to end** (rendering without a GPU, replay with depth and segmentation, starVLA training and evaluation). QwenPI does not fit one 48 GB card; this led to 7A.
- **Labels (4b, 4c).** Mug: 12 pretrain instances carried to 5 held-out ones, landing 0.89 and closing-axis median 12.9° with the ring fill, **0.94 / 12.0°** with the handle length aligned; `mug_8` goes from 0.59 / 22.8° to 0.84 / 10.9° (chosen after seeing it fail, tested on the same five mugs). The direction after touching, taken from the joint axis, agrees across kitchens at 1.00 (drawer), 0.98 (door), 0.91 (faucet handle). For the stove knob the translation direction stays unusable (0.15); turn axis plus sign is usable (0.85–0.93 per stove design). Cup and bowl cannot be tested: almost no demonstrations grasp them in the 8 tasks.
- **Base policy (4d): 46 % seen objects, 46 % unseen objects, 51 % in the target kitchens** (160 episodes each, one training seed). Two tasks sit near the floor: TurnOffStove 3/60, TurnOnSinkFaucet 12/60.
- **Checks of the base (4e).** Success is still rising at the end of training (17 %, 37 %, 46 % at 16 000, 32 000, 48 000 steps). At the stove the gripper gets within 8 cm of the knob in 17 of 20 episodes and does not turn it: the arm does not stop short. Seen against unseen instances: 57 % against 54 % (75 episodes per cell, four pick tasks), difference +2.3 points (95 %: −3.8 to +8.4), so a gap above about 8 points is excluded. 3.5 GPU hours used.
- **References (6b).** Of 12 papers checked, none moves the plan during training and rewrites the action labels, and none measures how far the action follows a changed plan; this is our gap (reading limits in 6b).
- **Earlier findings stand:** HOT3D can fill our map format but gives "how a person holds it" (section 5); two survey numbers were corrected by measurement (section 2).

**Where we are.** Step 0 and the first half of step 1 (labels, base policy) are finished, and the base policy has been checked (4a). Step 1's second half has started: **AFFO-20 (action obeys the plan) is running; this review has no result from it.** Waiting for the project lead on AFFO-2: questions 14–17 (training seeds, the proposal's uncommitted edits, step 1's pass criterion, closing two old issues).

**Decisions** (7A–13A are the project lead's replies on AFFO-2; full table in `docs/HANDOVER.md`, section 5)

| Date | Decision | By |
| --- | --- | --- |
| 24 Nov | survey data sets and extraction methods first, then pick the final experiment scope | project lead |
| 24 Nov | agents run on the Mac and control the server; one branch and worktree per issue; GPU 0 first | project lead |
| 25 Nov | scope 1B; compute not a constraint for now | project lead |
| 25 Nov | Pipeline v4 approved; step 0 starts, one GPU through the queue | project lead |
| 25 Nov | this weekly review is the one document the project lead reads | project lead |
| 26 Nov | **7A** backbone QwenOFT, one card, LoRA on the VLM; full fine-tuning when there are several cards | project lead |
| 26 Nov | **8A** step 1's first half starts (labels and base policy); one card at a time through the queue, at most 40 GPU hours | project lead |
| 26 Nov | **9A** `main` on GitHub, the Mac and the server stay identical (fast-forward only) | project lead |
| 26 Nov | **10A** a deep check of seven references on generalising a map | project lead |
| 26 Nov | **11A** knob label and `mug_8` handle now, CPU only (first answered 11B, changed ten minutes later) | project lead |
| 27 Nov | **12A** step 1's second half: base checks (≤ 4 GPU hours), then plan obedience (new 40 GPU hours) | project lead |
| 27 Nov | **13A** generalisation: measure first, in the checks; cup and bowl demonstrations later | project lead |
| 26 Nov | a research proposal of at most four pages; the weekly review follows London calendar weeks | project lead |
""")


def timeline_cells(md) -> None:
    """Section 8: what happened when, what changed (written once), and next week."""
    md(r"""
## 8 · Timeline, changes and next week

**This week (23–29 Nov, London time).** Source: `docs/HANDOVER.md`, sections 2 and 3, and the task records.

| Day | What happened |
| --- | --- |
| Mon 23 Nov | week-2 review for the group meeting; MuJoCo demo commands; pipeline figures redrawn |
| Tue 24 Nov | the advisor's feedback sets a wider scope; the project moves to Multica; two surveys done; hand-over summary written |
| Wed 25 Nov | scope 1B, **Pipeline v4 approved**; step 0 (AFFO-9, AFFO-10) and the HOT3D assessment (AFFO-11); step 0 ① ends with 1 of 6 groups passing |
| Thu 26 Nov | decisions 7A–11A; research proposal written; step 1 first half issued (AFFO-15 labels, AFFO-16 base policy, 24 h of training starts); AFFO-15 accepted at noon; AFFO-17 deep check issued and accepted in the evening; AFFO-18 issued 17:10 and delivered 17:36 |
| Fri 27 Nov | the Mac slept overnight and cut the agent's check-ups of the training (the training itself, on the server, was not affected); AFFO-16 delivered 14:18 UTC; decisions 12A, 13A at 15:09 UTC; AFFO-19 started 15:13 UTC |
| Sat 28 Nov | the three evaluation jobs of AFFO-19 finished (3.5 of 4 GPU hours) |
| Sun 29 Nov | the planned update of this review did not run (the agent account's usage limit); two check-ups of AFFO-19 on 28 Nov failed for the same reason |
| Mon 30 Nov (next week) | AFFO-19 accepted; AFFO-20 released; this review completed (AFFO-21) |

**What changed in the plan this week** (written once, here)

- **Backbone: from open to QwenOFT** with LoRA on one card (7A). The Pipeline figure (section 1), the table of v3 and v4, and sections 0, 4 and 8 now say so.
- **Step 1 split in two.** First half: labels and the base policy, done. Second half: the base checks (4a, done), then the obedience training (4b, AFFO-20, running).
- **Generalisation is measured before it is attacked** (13A). On the official split the unseen instances cost nothing measurable, so harder shapes (a handle beyond the source range, scaled objects, new categories) move to a later step, and cup and bowl demonstrations are postponed. Step 1's pass criterion may need rewriting for this (question 16).
- **The direction after touching comes from the joint axis**, not from where the gripper moved (4c); the knob records turn axis plus sign.
- **Tools and process:** the proposal and the seven-reference deep check were added; the check-ups of long jobs are now also registered by the lead because a sleeping Mac cuts agent runs (section 0).

**Next week.** Step 1, second half, **④b: action obeys the plan (AFFO-20, running).** It starts from the base policy at 48 000 steps and fine-tunes four variants for 12 000 steps each: R0 (control: no plan, same extra steps), R1 (plan embedding, no counterfactual plans), R2 (plan embedding, with counterfactual plans: the plan moved to another point or object, the action labels rewritten), R3 (plan drawn on the input image, with counterfactual plans). Two evaluations: does the gripper reach a moved plan (within 3 cm), and success with the correct plan on 8 tasks × seen and unseen objects × 20 episodes, paired with the base policy episode by episode. Budget: at most 40 GPU hours. **No result yet; it will appear in the next review.** Open for the project lead: questions 14–17 on AFFO-2.
""")
