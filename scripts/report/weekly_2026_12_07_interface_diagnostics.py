"""Section of the week-of-2026-12-07 review: S1-2, does the plan interface carry the plan? (AFFO-53, S1-2 of AFFO-49).

Imported by the weekly build script (one issue assembles the notebook; this file only holds the cells), which owns the
notebook and provides `ROOT`, `Image` and `display`. Every number below is copied from
docs/vla/2026-12-08_VLA_branch_affordance模块_S1-2接口诊断.md, which cites the run folders on the NAS. The figures are made by
scripts/rc365/s1_2_plot_diagnostics.py from `q1_summary.json`, `q1_pairs.csv` and `q7_summary.json` (copied next to them);
the plan given to a policy is the ground-truth plan (ORACLE); nothing is predicted from the image.
"""

MEDIA = "report/media/weekly_2026_12_07/interface_diagnostics"


def interface_diagnostics_cells(md, code) -> None:
    """Q1 figure and table, Q7 figure and table, at most ten lines of conclusions, then commands that can be copied."""
    md(r"""
## S1-2: does the plan interface carry the plan? (AFFO-53, AFFO-20 checkpoints, ORACLE plan)

**Pipeline part tested:** plan → action only, on the AFFO-20 models: **R1** plan embedding (route A) · **R2** route A + moved
plans · **R3** plan drawn on the images (route D) + moved plans. Two questions: (Q1) was obedience hidden by the scoring of
AFFO-20, and (Q7) does the output change with the plan on the same frame (open loop)?
""")
    md(r"""
**Q1: re-scored with every episode in the denominator (160 per model).** Left: where the first event went when the plan was
moved by 10 cm. Right: the paired displacement f = (eef moved − eef true)·û / 10 cm; 1 = reached the moved contact, 0 = did not move
(dashed: 0.5).
""")
    code(f'Image(filename=str(ROOT / "{MEDIA}/q1_follow.png"), width=1000)')
    md(r"""
| | followed (3 cm) | followed (5 cm) | went to the original (3 cm) | f, mean [95%] | f median | share f ≥ 0.5 |
| --- | --- | --- | --- | --- | --- | --- |
| R1 | 0/160 | 1/160 | 85 | 0.24 [0.08, 0.46] | 0.05 | 6% |
| R2 | 5/160 | 22/160 | 13 | **0.53** [0.47, 0.59] | 0.55 | 58% |
| R3 | 1/160 | 5/160 | 37 | 0.28 [0.22, 0.35] | 0.25 | 19% |
""")
    md(r"""
**Q7: open-loop gain.** The same frame, only the plan changes to another real target of the scene (red) or to a random shift of the
same size (grey); gain γ = share of the label change the output realises. Green band ≥ 0.7 (high), red band < 0.3 (low); 93 snapshots of 47
demonstration episodes, 95% intervals over episodes. **The frames are in the training set of AFFO-20** (limits in the record).
""")
    code(f'Image(filename=str(ROOT / "{MEDIA}/q7_gain.png"), width=1000)')
    md(r"""
| 12k | γ real | γ random shift | γ grey images | branch |
| --- | --- | --- | --- | --- |
| R1 | 0.04 | 0.03 | 0.06 | low and flat |
| R2 | 0.56 [0.44, 0.67] | 0.51 | 0.37 | in between (reported only) |
| R3 | 0.35 [0.27, 0.42] | 0.32 | 0.12 | in between (reported only) |
""")
    md(r"""
### What we found

- **R2's obedience was partly hidden:** given a plan 10 cm off it moves half-way towards it (f = 0.53, 58% of episodes ≥ 0.5), yet only 3% reach within 3 cm. R1 is a real failure (median f 0.05; γ 0.04, flat from 4k to 12k).
- **R3 is not separable from R1 in Q1** (R3 − R1 = +0.05 [−0.18, 0.23]); open loop it realises γ = 0.35, and almost nothing with grey images (0.12): the drawn plan needs the objects in the picture.
- **R2 follows any shift of the plan, not specifically a real other target:** γ 0.56 against 0.51 for a random shift (difference +0.05 [0.01, 0.09]). With grey images the plan alone still gives 0.37.
- **Gain grows with the size of the edit** (R2: 0.27 for other targets closer than 30 cm, 0.72 for farther ones; not pre-registered); the 10 cm moves of AFFO-20 are on the small side.
- **Limits:** the frames are in the training set; 47 episodes with another target (OpenDrawer 6, CounterToStove 1); pick tasks use the centre of a distractor object; one seed. Inference, untested: the plan embedding is a small part of the action-token states (norm ratio 0.014 for R2-12k).
""")
    md(r"""
### Run it

```bash
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/s1_2_q1_rescore.py --config configs/s1_2/q1.yaml
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/s1_2_q7_report.py --config configs/s1_2/q7.yaml
/data/xinyizheng/envs/starvla/bin/python scripts/rc365/s1_2_plot_diagnostics.py
```

The GPU part (about 16 minutes on one card, through the shared queue) is in `EXPERIMENTS.md`, section 13.
""")
