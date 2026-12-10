"""Section of the week-of-2026-12-07 review: S3-1, how much of the 3D plan does the policy use? (AFFO-59).

Imported by the weekly build script (one issue assembles the notebook; this file only holds the cells), which owns the
notebook and provides `ROOT`, `Image` and `display`. Every number below is copied from
docs/vla/2026-12-10_VLA_branch_affordance模块_S3-1_3D内容消融.md, which cites the run folders on the NAS. The figures are made by
scripts/rc365/s3_1_plot_content.py from `openloop_summary.json`, `edit_summary.json` and `closed_loop_summary.json` (copied next to
them); the plan given to a policy is the ground-truth plan (ORACLE); nothing is predicted from the image.
"""

MEDIA = "report/media/weekly_2026_12_07/affordance_content"


def affordance_content_cells(md, code) -> None:
    """Three plan contents, open loop, single-field edits, closed loop, at most ten lines of conclusions, then commands."""
    md(r"""
## S3-1: how much of the 3D plan does the policy use? (AFFO-59, ORACLE plan)

**Pipeline part tested:** plan → action, route F (FiLM) of S2-2 with three plan contents; the plan is the 21-number ground-truth record in the robot base frame.
**L1** keeps `reach_far`, `reach_near`, `kind` (contact position and event type) · **L2** adds `approach`, `closing` · **L3** keeps all 21 numbers (= S2-2's F, not retrained).
One config item (`framework.plan.keep`) zeroes the rest inside the model, the same place in training, open loop and closed loop; L1 and L2 differ from S2-2's F only in that item and the run id;
all three are 4000 steps of the same 12000-step schedule (same learning rate at 4000 steps).
""")
    md(r"""
**Open loop** on S2-2's 148 frames of unseen kitchens (75 episodes): the same frame, the plan changed to another real target (red) or by the same distance in a random direction (grey); gain γ = share of the label change the output realises, 95% intervals over episodes.
The edit only moves `reach_far`, `reach_near`, which all three levels keep, so this panel cannot tell the levels apart; it asks whether the contact position is heard.
""")
    code(f'Image(filename=str(ROOT / "{MEDIA}/openloop_gain.png"), width=1000)')
    md(r"""
| 4k steps | γ real | γ random direction | real − control | cosine real | cosine random |
| --- | --- | --- | --- | --- | --- |
| L1 contact + kind | 0.50 [0.44, 0.57] | 0.47 | +0.03 [−0.03, 0.08] | 0.70 | 0.72 |
| L2 + approach, closing | 0.54 [0.47, 0.61] | 0.51 | +0.03 [−0.03, 0.08] | 0.70 | 0.72 |
| L3 all 21 numbers | 0.49 [0.43, 0.55] | 0.48 | +0.01 [−0.04, 0.05] | 0.70 | 0.73 |
""")
    md(r"""
**Single-field edits on L3 4k** (397 snapshots of human demonstrations, 6 tasks, 14 / 8 / 3 steps before the first contact). Only one field is changed (approach turned 45° about the vertical, closing line turned 30° about the approach, motion turned 45°);
the expected change of the action chunk was written down before the GPU job (`configs/rc365/s3_1/edits.yaml`, `field_edits.py`); the control turns the same field by the same angle about a random axis. γ = share of the expected change realised, cosine = its direction.
""")
    code(f'Image(filename=str(ROOT / "{MEDIA}/edit_fidelity.png"), width=1000)')
    md(r"""
| field | snapshots / episodes | γ real | cosine real | γ control | cosine control | reading (fixed beforehand) |
| --- | --- | --- | --- | --- | --- | --- |
| approach | 193 / 101 | −0.06 [−0.07, −0.05] | −0.65 [−0.70, −0.59] | −0.04 | −0.58 | not heard |
| closing | 320 / 160 | 0.00 [−0.00, 0.00] | 0.00 [−0.06, 0.07] | 0.00 | 0.08 | not heard |
| motion | 84 / 49 | 0.01 [0.00, 0.01] | 0.21 [0.14, 0.28] | 0.00 | 0.09 | not heard |
""")
    md(r"""
**Closed loop** (S2-2's condition: 8 tasks × 10 seeds, the true plan and the plan moved 10 cm, 80 + 80 episodes per level, all in the denominator; L3 = S2-2's run). From left: success, first event within 3 / 5 cm of the moved contact,
paired displacement f, and the angle error of the gripper at the first event given the true plan (approach direction and closing line against the plan's; dashed 20°).
""")
    code(f'Image(filename=str(ROOT / "{MEDIA}/closed_loop.png"), width=1300)')
    md(r"""
| | success (true plan) | success (moved plan) | followed 3 cm | followed 5 cm | f, mean [95%] | approach error, median | closing error, median |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L1 | 37/80 (46%) | 12/80 (15%) | 2/80 | 11/80 | 0.58 [0.45, 0.74] | 44.2° | 9.6° |
| L2 | 34/80 (42%) | 10/80 (12%) | 6/80 | 13/80 | 0.60 [0.45, 0.73] | 42.4° | 8.8° |
| L3 | 40/80 (50%) | 9/80 (11%) | 4/80 | 13/80 | 0.65 [0.52, 0.82] | 42.5° | 8.7° |

Paired by scene, L3 − L1 and L3 − L2: f +0.06 [−0.12, 0.26] and +0.04 [−0.10, 0.21]; success with the true plan +0.04 [−0.05, 0.12] and +0.07 [−0.01, 0.16]; every interval contains 0.
""")
    md(r"""
### What we found

- **The three plan contents cannot be told apart** in the open loop (γ 0.50 / 0.54 / 0.49), the closed loop (success 46% / 42% / 50%, f 0.58 / 0.60 / 0.65, paired intervals contain 0) or the angle errors.
- **Every level hears the contact position about as much as a random shift of the same size** (real − control +0.01 to +0.03, intervals contain 0): it reacts to how much the plan changes, not in which direction. Same finding as S2-2's F.
- **Single-field edits are not heard:** the output changes by 0–9% of the expected change for approach, closing and motion, and real and control are alike (the approach cosine is −0.65 for the real edit and −0.58 for the control).
- **The closing-line error is small even for L1, which has no closing line** (median 9.6°, 57/67 within 20°), so a small closing error is not evidence that the policy used the plan's closing line. The approach error is about 45° in all three levels, also with the full plan.
- **Inference (not tested):** the policy uses the contact position; approach, closing and motion are not a source of action in this training (4000 steps, counterfactuals that only moved the contact).
- **Limits:** one seed; 4000 of 12000 steps; 80 + 80 episodes per level (differences below about 10 points of success or 0.15 of f cannot be seen); the open-loop edit moves only the two reach slots; ORACLE plans; no map heat map exists for these runs (route F is given the true plan).
""")
    md(r"""
### Watch one episode in the simulator

The first 10 episodes of every cell were recorded (simulator states, actions, the plan of every query; 49 MB per level). Render the true and the moved plan of one scene side by side (CPU, software rendering, writes an mp4):

```bash
source envs/server/robocasa365_env.sh
S=$W/runs/affordance_module/s3_1_content_v1/closed_loop/s3_1_L1_4000_plan_A/states
PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/render_plan_episode.py \
    --states $S/CoffeeSetupMug_A_true_000 --states $S/CoffeeSetupMug_A_moved_000 \
    --label "true plan" --label "moved plan" --out $W/runs/affordance_module/s3_1_content_v1/videos/L1_CoffeeSetupMug_000.mp4
```
""")
    md(r"""
### Run it

```bash
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/s3_1_openloop_report.py --config configs/rc365/s3_1/openloop.yaml
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/s3_1_edit_report.py --config configs/rc365/s3_1/edits.yaml
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/s3_1_closed_loop_report.py --config configs/rc365/s3_1/closed_loop.yaml
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/s3_1_plot_content.py
```

The GPU parts (two trainings, the edit inference, the open-loop job, three closed-loop jobs; 7.67 GPU hours in all, through the shared queue) are in `EXPERIMENTS.md`, section 23b.
""")
