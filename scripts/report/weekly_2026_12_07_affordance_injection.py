"""Section of the week-of-2026-12-07 review: S2-2, which way of giving the policy the plan makes it follow it? (AFFO-55).

Imported by the weekly build script (one issue assembles the notebook; this file only holds the cells), which owns the
notebook and provides `ROOT`, `Image` and `display`. Every number below is copied from
docs/vla/2026-12-09_VLA_branch_affordance模块_S2-2_注入方式对比.md, which cites the run folders on the NAS. The figures are made by
scripts/rc365/s2_2_plot_injection.py from `q7_summary.json` and `closed_loop_summary.json` (copied next to them);
the plan given to a policy is the ground-truth plan (ORACLE); nothing is predicted from the image.
"""

MEDIA = "report/media/weekly_2026_12_07/affordance_injection"


def affordance_injection_cells(md, code) -> None:
    """Open-loop figure and table, closed-loop figure and table, at most ten lines of conclusions, then commands."""
    md(r"""
## S2-2: which way of giving the policy the plan makes it follow it? (AFFO-55, ORACLE plan)

**Pipeline part tested:** plan → action only, four routes on the same QwenOFT base, data and schedule: **R2** the plan embedding added to the
action tokens (AFFO-20) · **R3** the contact drawn on the images (AFFO-20) · **F** FiLM: scale and shift of the action tokens (new) · **M** map token: the
contact as a Gaussian map on the visual-token grid, the top-4 tokens per view read by a cross-attention (new; the plan vector does not reach the model).
All with moved-plan training samples, 2000 and 4000 steps of the 12000-step schedule (R2 and R3 are AFFO-20's checkpoints; the recorded configs differ
only in the `plan` section).
""")
    md(r"""
**Open loop, on frames the interfaces never trained on** (human demonstrations of the target split: 10 unseen kitchens and instances; 148 snapshots of 75
episodes, 5 tasks). The same frame, only the plan changes to another real target (red) or to a random shift of the same size (grey); gain γ = share of the
label change the output realises. Green band ≥ 0.7 (high), red band < 0.3 (low); 95% intervals over episodes.
""")
    code(f'Image(filename=str(ROOT / "{MEDIA}/q7_gain.png"), width=1100)')
    md(r"""
| 4k steps | γ real | γ random direction | real − control | cosine | γ grey images | branch |
| --- | --- | --- | --- | --- | --- | --- |
| R2 additive | 0.27 [0.23, 0.32] | 0.23 | +0.04 [−0.00, 0.08] | 0.61 | 0.27 | low but rising |
| R3 drawn | 0.12 [0.08, 0.16] | 0.14 | −0.02 [−0.06, 0.02] | 0.42 | 0.03 | low and flat |
| F FiLM | **0.49** [0.43, 0.55] | 0.48 | +0.01 [−0.04, 0.05] | 0.70 | 0.35 | in between |
| M map token | 0.04 [0.03, 0.05] | 0.03 | +0.01 [0.01, 0.02] | 0.43 | 0.04 | low and flat |
""")
    md(r"""
**Closed loop** (8 tasks × 10 seeds, the plan moved 10 cm as in AFFO-20's `plan_eval_A`; 80 episodes given the true plan and 80 given the moved one, all in
the denominator). Left: first event within 3 and 5 cm of the moved contact. Middle: the paired displacement f = (eef moved − eef true)·û / 10 cm (1 = reached
the moved contact, 0 = did not move; dashed 0.5). Right: task success.
""")
    code(f'Image(filename=str(ROOT / "{MEDIA}/closed_loop.png"), width=1100)')
    md(r"""
| | success (true plan) | success (moved plan) | followed 3 cm | followed 5 cm | f, mean [95%] | f median |
| --- | --- | --- | --- | --- | --- | --- |
| R2 additive | 31/80 (39%) | 24/80 (30%) | 2/80 | 6/80 (8%) | 0.39 [0.26, 0.52] | 0.33 |
| R3 drawn | 23/80 (29%) | 20/80 (25%) | 0/80 | 6/80 (8%) | 0.30 [0.13, 0.54] | 0.12 |
| F FiLM | **40/80 (50%)** | 9/80 (11%) | 4/80 (5%) | 13/80 (16%) | **0.65** [0.52, 0.82] | 0.57 |
| M map token | 27/80 (34%) | 29/80 (36%) | 0/80 | 1/80 (1%) | 0.22 [0.05, 0.45] | 0.04 |
""")
    md(r"""
### What we found

- **No route's open-loop edit effect is clearly above the random-direction control:** real − control is at most +0.04 and its interval contains 0 for R2, R3 and F (M: +0.01 [0.01, 0.02] on a gain of 0.04).
- **FiLM has the highest gain (0.49) and the control is 0.48, because it follows the direction of either edit:** on the random edit its
  output moves along that edit (cosine 0.73), not along the real one (0.03). Real ≈ control means the routes treat a plan on a real object and
  a plan in empty space alike: they follow the plan's geometry, with no pull of their own towards real objects. (VLA Lead's check at acceptance; the
  delivered text said FiLM ignores the direction, which the data do not support.)
- **FiLM also has the highest closed-loop f (0.65 [0.52, 0.82]; R2 0.39 [0.26, 0.52]; paired on the same 80 scenes F − R2 = +0.26 [+0.08, +0.45]):** yet only 16% of its episodes reach within 5 cm of the moved contact, and success falls from 50% to 11% when the plan is moved. The other routes barely change.
- **The map token barely uses the plan:** gain 0.04, f median 0.04, success 34% / 36% before and after the move. Not tuned; 4000 steps only. (Inference: the zero-initialised cross-attention needs more steps or a larger learning rate.)
- **Drawing the plan on the image (R3) is not better than adding it (R2)** in either test, and in the open loop it does almost nothing with grey images (0.03).
- **Limits:** one seed; 4000 of 12000 steps; no tuning of F and M; 80 episodes per cell; no random-direction control in the closed loop; the open-loop edit only moves the reach slots; ORACLE plans.
""")
    md(r"""
### Run it

```bash
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/s1_2_q7_report.py --config configs/rc365/s2_2/openloop.yaml
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/s2_2_closed_loop_report.py --config configs/rc365/s2_2/closed_loop.yaml
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/s2_2_plot_injection.py
```

Watch one closed-loop episode of F, true and moved plan side by side (server, CPU, renders a video):

```bash
source envs/server/robocasa365_env.sh
R=$W/runs/affordance_module/s2_2_injection_v1/closed_loop/s2_2_F_4000_plan_A/states
PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/render_plan_episode.py --states $R/OpenDrawer_A_true_000 \
    --states $R/OpenDrawer_A_moved_000 --label "true plan" --label "moved plan" --out F_OpenDrawer_000.mp4
```

The commands run on branch `agent/vla-engineer/affo-55` (the code comes to `main` with AFFO-20). The GPU parts (training, the open-loop job,
the closed-loop jobs; 9.73 GPU hours in all, through the shared queue) are in `EXPERIMENTS.md`, section 22.
""")
