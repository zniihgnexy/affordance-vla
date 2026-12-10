"""Section of the week-of-2026-12-07 review: R0, the first visual review package of the affordance map in use (AFFO-65).

Imported by the weekly build script (one issue assembles the notebook; this file only holds the cells), which owns the
notebook and provides `ROOT`, `Image` and `display`. The figure is made by `scripts/report/build_r0_review.py` (it copies
`flow.png` here); every number is copied from docs/vla/2026-12-09_VLA_branch_affordance模块_S3-V_R0审核包.md.
"""

MEDIA = "report/media/weekly_2026_12_07/affordance_r0_review"
NOTEBOOK = "report/experiments/2026-12-09_affordance_R0_review.ipynb"


def affordance_r0_review_cells(md, code) -> None:
    """Pipeline sentence, the flow figure of one success and one wrong target, what it shows, the pointer to the full package."""
    md(r"""
## R0: the learned map in use, drawn step by step (AFFO-65, the first of three review packages)

**Pipeline part shown:** the whole chain of S3-2 for the 80 episodes of the closed loop: two views → frozen vision features → residual dense map head →
decoded candidates → `interaction_record/v1` → the 21-number plan → FiLM F 4k → gripper path → success or failure. Nothing is new here; this is the member's
request (2026-12-09) to *see* the map being used, so the final output can be judged against what was expected.
""")
    code(f'Image(filename=str(ROOT / "{MEDIA}/flow.png"), width=1250)')
    md(r"""
**What the figure shows.** Top: an episode that succeeded, the selected contact 2.5 cm from the true one; bottom: a wrong-target episode, the selected contact 65 cm from the true one and the gripper's distance
to the true contact never getting below 18 cm. The plan's 21 numbers are in blue where the map made them (12) and yellow where the simulator filled them in (9: motion, turn, kind).

**What it means.** Of 80 episodes only 14 select a contact within 3 cm of the true one; 29 select another place (> 10 cm), 37 are 3–10 cm off. Where the map is right and the actions follow it, 8 of 11 succeed. The picture of
the failure is therefore a picture of the map's choice, not of the policy. (Fact: 80 episodes, S3-2's counts reproduced from the review bundle. Inference: the policy follows a plan it is given; this review does not test a better plan.)

**The map itself (second column).** The dense maps were recomputed on one GPU card (a one-minute queue job, same device and precision as the S3-2 run): decoded again they match the saved plans within 1 mm in 80 of 80 episodes (the CPU recompute of the first round matched in 28 of 80 and was not used). In the 43 drawn episodes the cell with the highest score predicts a contact within 3 cm of the true one in 7, 3-10 cm in 12, and more than 10 cm in 24; in 40 of 43 at least one high-score cell (score >= 0.5) lies within 10 cm of the true contact, but the high-score area is a broad patch, not the handle alone. (Fact: counts over the drawn episodes. Inference: the wrong targets start in the map, not in the decoding.)
**Full package** (all 80 episodes, 43 pages with panels A-G, 24 videos, checklist): `report/experiments/2026-12-09_affordance_R0_review.ipynb`.
""")
