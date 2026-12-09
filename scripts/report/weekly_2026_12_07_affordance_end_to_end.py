"""Section of the week-of-2026-12-07 review: S3-2, the plan made from a learned map, end to end (AFFO-60).

Imported by the weekly build script (one issue assembles the notebook; this file only holds the cells), which owns the
notebook and provides `ROOT`, `Image` and `display`. Every number below is copied from
docs/vla/2026-12-09_VLA_branch_affordance模块_S3-2_端到端.md, which cites the run folders on the NAS. The figures are made by
scripts/rc365/s3_2_plot.py from `s3_2_summary.json` and `closed_loop_summary.json` (copied next to them).
"""

MEDIA = "report/media/weekly_2026_12_07/affordance_end_to_end"


def affordance_end_to_end_cells(md, code) -> None:
    """Pipeline sentence, head comparison, calibration, closed-loop figure and table, failure classes, findings, commands."""
    md(r"""
## S3-2: from the image to the action, end to end (AFFO-60)

**Pipeline part tested:** the whole chain, nothing given from the simulator's truth except what a map does not hold.
Two third-person views at the episode start → the frozen S2-1 vision features → the **residual-depth dense head** (new: contact depth =
the sensor's surface depth at the pixel + a learned residual) → deterministic decode → the candidate the instruction names → the
`interaction_record` → the 21-number plan (frame change explicit: heads' frame → AFFO-20 base frame) → FiLM F at 4000 steps (AFFO-55).
Taken from the simulator and marked in every episode (`plan.gt_fields`): **kind, motion, turn** and the moment the plan ends.
""")
    md(r"""
**1. The head.** Only the dense head is retrained (3 seeds, S2-1's cache, labels and split). 3 cm hit and target ranked first, unseen kitchen +
instance, mean ± std over seeds; the dashed line is the true contact depth swapped in (S2-1: 46.9 % at far30).
""")
    code(f'Image(filename=str(ROOT / "{MEDIA}/heads.png"), width=1000)')
    md(r"""
| far30 (main) | S2-1 dense | S3-2 residual dense |
| --- | --- | --- |
| 3 cm hit | 16.0 ± 1.0 % | **17.3 ± 1.1 %** |
| contact depth error at the contact cell (median) | 5.0 ± 0.2 cm | 4.9 ± 0.2 cm |
| named target ranked first | 62.7 ± 0.8 % | 64.5 ± 1.0 % |
| 3 cm hit at far15 / lead30 | 9.2 ± 1.6 / 8.2 ± 0.5 % | **13.6 ± 1.1 / 11.0 ± 0.4 %** |
""")
    md(r"""
**2. Confidence.** Reliability of the candidates' confidence (share within 3 cm of a demonstrated contact), before and after the temperature fitted
on the validation frames only. Every bin is over-confident; ECE 0.25 [0.248 to 0.266 over seeds], S2-1's dense head 0.269; the temperature
(1.08, 0.84, 0.84) changes ECE by at most 0.011.
""")
    code(f'Image(filename=str(ROOT / "{MEDIA}/calibration.png"), width=900)')
    md(r"""
**3. Closed loop.** 8 tasks × the first 10 seeds of AFFO-20's `plan_eval_A`, true-plan condition, 80 episodes, all in the denominator; paired
with FiLM F 4k's true-plan rows of the same seeds (AFFO-55). The seen-kitchen scenes of `plan_eval_A` are a different kind of generalisation
from the map head's test (unseen kitchens and instances).
""")
    code(f'Image(filename=str(ROOT / "{MEDIA}/closed_loop.png"), width=800)')
    md(r"""
| | true plan (F 4k) | plan from the learned map |
| --- | --- | --- |
| success | 40/80 | **17/80** (paired difference −0.29 [−0.40, −0.19]; both 16, only map 1, only true 24) |
| first event within 3 / 5 cm of the **true** contact | 49 / 60 | 22 / 36 |
| first event within 3 / 5 cm of the **given** contact | 49 / 60 | 19 / 31 |
""")
    code(f'Image(filename=str(ROOT / "{MEDIA}/attribution.png"), width=1000)')
    md(r"""
| failure class (80 episodes) | episodes | of them successful |
| --- | --- | --- |
| map wrong (> 3 cm from the true contact): wrong place > 10 cm 29, right place 3 to 10 cm 37 | 66 | 9 |
| map right, the action did not follow | 3 | 0 |
| map right, followed, no success | 3 | 0 |
| map right, followed, success | 8 | 8 |

AUROC of the chosen candidate's confidence for "map wrong": **0.60 [0.45, 0.76]**.
""")
    md(r"""
### What we found

- **The map is the bottleneck of the chain:** 66 of 80 episodes start from a contact more than 3 cm away from the true one, 29 of them in the wrong place (> 10 cm). Success falls from 40/80 to 17/80.
- **The residual head is a small gain at the main setting (16.0 → 17.3 %) and larger at far15 and lead30 (+4.4, +2.8 points);** the depth error at the contact cell does not move (5.0 → 4.9 cm). The sensor depth alone changes nothing (S2-1's head decoded on it equals the delivered one). Inference: depth was not the main error; the gap to 46.9 % comes from where the head puts the contact in the image and which candidate it ranks first.
- **Confidence does not tell a wrong map from a right one:** AUROC 0.60 with an interval that contains 0.5, over-confident in every bin, and temperature scaling does not repair it.
- **A wrong map does not always fail:** 9 of 66 map-wrong episodes still succeed (PickPlaceSinkToCounter 3, OpenCabinet 2, OpenDrawer 2, PickPlaceCounterToCabinet 1, PickPlaceCounterToStove 1; inference: on these tasks a contact a few centimetres off can still open or pick). When the map is right and the action follows it, 8 of 11 succeed. Per task, success with the map's plan against the true plan: CoffeeSetupMug 0/4, OpenCabinet 3/5, OpenDrawer 4/6, PickPlaceCounterToCabinet 6/7, PickPlaceCounterToStove 1/4, PickPlaceSinkToCounter 3/8, TurnOffStove 0/0, TurnOnSinkFaucet 0/6 (F 4k never succeeds on TurnOffStove, even with the true plan).
- **Limits:** one head seed in the loop (the best on validation); the map is read once at the episode start; kind, motion, turn and the plan end come from the simulator; 5 of 80 episodes (4 TurnOnSinkFaucet, 1 PickPlaceSinkToCounter) were reset to a frame that differs in pixels from the one the map was read from (none succeeded either way); one run of 80 episodes.
""")
    md(r"""
### Run it

```bash
# heads (CPU labels exist from S2-1; GPU about 0.17 h), tables and the closed loop (queue, about 0.75 h), report, figures
bash scripts/server/submit_queue_job.sh 164 s3_2_train_heads 16000 1 "cards=0 1 2 3 5 6 7" -- bash $PWD/scripts/affordance/run_s3_2_train_gpu.sh
python scripts/rc365/s3_2_plot.py --refresh      # figures of this section (Mac, CPU)
```

Watch one end-to-end episode (server, CPU): left the learned map's contact (red) given to the policy, right the true one (green):

```bash
source envs/server/robocasa365_env.sh
R=$W/runs/affordance_module/s3_2_end_to_end_v1/closed_loop/s3_2_F_4000_pred_plan/states
PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/render_end_to_end_episode.py --states $R/OpenDrawer_A_true_000 --out OpenDrawer_000.mp4
```

The video of this episode is tracked at `report/media/weekly_2026_12_07/affordance_end_to_end/OpenDrawer_000_end_to_end.mp4`.
Full command list: `EXPERIMENTS.md` section 24.
""")
