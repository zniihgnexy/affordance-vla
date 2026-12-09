"""Opening of the review of 30 Nov - 6 Dec 2026: the week on one figure, the table, the change of direction (3 Dec).

Imported by build_weekly_2026_11_30.py, which owns the notebook and provides `ROOT`, `Image` and `display` (media by path).
Numbers are copied from the task records named in the table (docs/vla/ and the delivery comments of each issue); nothing is
computed here. Status of 6 Dec 2026, 15:00 UTC.
"""

BRIEFING = "2026-12-03_proposal_briefing.ipynb"
FIGURE = "report/media/weekly_2026_11_30/overview/v4_week_map.png"


def overview_cells(md, code) -> None:
    md(f"""
# Week 5 review · 30 Nov – 6 Dec 2026 (London time)

**Repository:** `affordance-vla` · written 6 Dec 2026 on the Mac · for the project lead

**Read first:** the 3 Dec project meeting has its own notebook, [`{BRIEFING}`]({BRIEFING}) (the idea, the model, the evidence so far). This
review is the week's record: what was run, where it sits in the pipeline, what it shows and what it does not.

**Order:** 0 the week on one figure · 1 the change of direction (3 Dec) · 2 does the action obey the plan (AFFO-20) · 3 3D interaction
sphere on parts (AFFO-32) · 4 on objects (AFFO-36) · 5 closed-loop simulator tests (AFFO-34) · 6 RoboCasa365 on the Mac (AFFO-24, 25) ·
7 infrastructure · 8 Run it on the Mac · 9 decisions, timeline, next week

- Pictures and simulator clips first, then a few lines. Every number is copied from a task record; the notebook computes nothing.
- **ORACLE** = taken from simulator state (ground truth), never from a model; **real** = measured on a run. Each section says which is which.
- **under review** = delivered, the acceptance by VLA Lead is still open on 6 Dec; the numbers are those of the task's own record and may change.
- Images and clips are linked by path (`report/media/`), so the notebook is small; open it from a checkout of the repository.
""")
    md("""
## 0 · The week on one figure

Pipeline v4 (3 Dec version). Letters mark which part each experiment of the week tests; green = the interaction representation
(where, how, what moves after), red = whether the action executes it.
""")
    code(f'display(Image(filename=ROOT / "{FIGURE}", width=1100))')
    md(r"""
| | Experiment (issue) | Tests | One number | What it says | Status |
|---|---|---|---|---|---|
| **D** | Does the action obey the plan? R0–R3, RoboCasa365, QwenOFT, ORACLE plan (AFFO-20) | plan → action, kitchen | plan moved 10 cm: gripper reaches the moved contact (3 cm) in 0/140, 5/110, 1/114 episodes (R1, R2, R3) | as measured, the action does not follow the plan in the kitchen; **part of this may be caused by the measurement, share unknown** (episodes without a first event left the denominator; the evaluation plan uses task-average directions, training per-demonstration ones; part tasks re-pick the nearest handle before the event). The right plan raises success only for R2 on condition B (89/160 vs 75/160, p = 0.049) | **under review** |
| **B** | 3D interaction sphere on parts: drawer, door, knob, faucet (AFFO-32) | what the representation holds | unseen kitchens, action type: 0.92 geometry + plan, 0.87 plan only, 0.67–0.83 geometry only | the sphere carries something the plan does not, but not enough alone | accepted, in `main` |
| **C** | The same on objects: 18 pick-and-place tasks (AFFO-36) | what the representation holds | unseen kitchens, 5 shape classes: 0.88 sphere, 0.66 point + direction | for objects the sphere separates grasp types better than the plan's numbers, not the grasp direction | **under review** |
| **E** | Closed-loop simulator tests, desk (AFFO-34, part 1) | plan → contact → action | plan contact exact 24/24, 2 cm off 16/24, 4 cm off 0/24 | a plan-obeying action tolerates about 2 cm; ORACLE plan, scripted controller, so an upper bound | accepted, in `main`; RoboCasa part not done |
| **A** | RoboCasa365 on the Mac: replay a demonstration with its label, replay rollouts (AFFO-24, 25) | label source; viewer for rollouts | Mac labels equal the server's to 1e-6 (contact points within 1.5 mm); render against video 34–38 dB | what the later steps predict can be watched on the Mac; no model runs here | accepted, in `main` |

*Not delivered, not in this review's numbers:* AFFO-35 (watch a real policy's closed-loop rollouts on the Mac, backlog), the RoboCasa365 part of AFFO-34
(todo), AFFO-33 second part (merge the server's four environments, waits for release), the second training seed of 14A (paused). See section 9.
""")


def direction_cells(md) -> None:
    md(r"""
## 1 · The change of direction (3 Dec)

**Why.** The project lead's two doubts, checked against the code and the records, both held. (1) The map head scores image cells and
estimates depth from one picture: it returns one ambiguous point, not something learned from the category-level 3D interaction map
(in the desk phase its target was "object position + mean grasp offset"; the 3D map has not yet been used to train it, and in the kitchen it has
not been trained at all). (2) "Make the action obey a plan" is not new: *Fast Plans, Faithful Actions*, SIDO, RT-Trajectory, HAMSTER and
GAM have done it, and AFFO-20's moved-plan samples did not reproduce it in the kitchen (section 2).

**What changed.**
1. The main contribution is now **an interaction representation for action that carries over to other objects of the same category**
   (category-level 3D interaction map plus the interaction sphere, learned from exact 3D interactions in simulation). "The action
   obeys the plan" is a necessary means, not the contribution.
2. Counterfactual samples become **affordance-based**: switch the target, recompute *its* affordance (contact and direction), change the
   instruction to match; add samples with the same instruction and another feasible grasp of the same object, so the model cannot read only the instruction.
   (AFFO-20 shifted the contact 5–12 cm at random in 85 % of the samples and used another demonstration's contact in 15 %; it never switched the target.)
3. The map head is to become a real affordance map: category labels, closing direction, finer features, wrist view, several cells handed on.
4. Generalisation is to be shown in conditions where the base policy fails (the base policy does not drop on unseen instances, AFFO-19).
5. Unchanged: kitchen (RoboCasa365), QwenOFT, one card with LoRA, the end-of-January checkpoint (NeurIPS 2027, IROS 2027 as the narrower fallback).

**What is not done for now.** The first verification step (retrain with affordance-based counterfactuals and ground-truth plans, compare with R2,
about 12 GPU hours) is not issued. AFFO-20 and AFFO-36 are accepted and recorded only: no new experiment issue, including the second seed of 14A.
Record: `docs/HANDOVER.md` section 2, last entry; decision table, section 5.
""")
