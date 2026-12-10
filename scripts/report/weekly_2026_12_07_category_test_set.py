"""Section of the week-5 review (2026-12-07): hard test set and the base-policy drop gate, S4-0 (AFFO-62 of AFFO-49).

Imported by the script that assembles the notebook (AFFO-22), which provides `ROOT`, `Image`, `Video` and `display`.
Every number is copied from docs/vla/2026-12-10_VLA_branch_类别泛化_S4-0_难测试集.md, which cites the run folder on the NAS
(runs/rc365_category/s4_0_v1/, eval/table.md and run_record.json). Media: report/media/weekly_2026_12_07/category_test_set/,
collected by scripts/report/s4_0_weekly_media.py from the executed gallery notebook
(report/experiments/2026-12-10_s4_0_failure_gallery.ipynb).
"""

MEDIA = "report/media/weekly_2026_12_07/category_test_set"


def category_test_set_cells(md, code) -> None:
    """What it tests, figures, conclusions (at most ten lines), commands."""
    md(r"""
## 9 · Hard test set and the base-policy drop gate, S4-0 (AFFO-62)

**Part of the pipeline it tests.** The claim to be tested in stage 5 is that a plan from a category-level affordance map helps on *new instances of the same
category*. Before spending GPU hours on that, this step asks whether the base policy (AFFO-16, `steps_48000`, no plan) drops on such instances at all.
Two platforms: **M** = CoffeeSetupMug x grasp the handle, **D** = OpenDrawer x pull open. Seven cells, 60 paired episodes each (a seed should give the same kitchen in every cell, and does in D; in M it does not in 4-7 of 60 episodes per cell, see below;
the swap happens after the sampler ran). M: `seen` (pretrain mug), `tall_thin` (same mug scaled 0.8 x 0.8 x 1.3), `short_wide` (1.25 x 1.25 x 0.75),
`long_handle` (`mug_8`). D: `seen` (the style's own handle), `heldout_handle` (a handle model no pretrain demonstration shows; 13 of 51 registered), `handle_small` (0.7 scale).
Gate: a cell at least 15 points below seen, paired bootstrap 95 % interval above 0, on each platform.

*One sample per condition, same seed (whole frame, then a crop around the mug or the handle):*
""")
    code(f'display(Image(filename=str(ROOT / "{MEDIA}/condition_samples.jpg"), width=700))')
    md(r"""
*Success per cell with Wilson 95 % intervals, paired drop against seen with its bootstrap interval and the 15-point line, and the failure attribution (60 episodes per cell, all in the denominator):*
""")
    code(f'display(Image(filename=str(ROOT / "{MEDIA}/summary.jpg"), width=900))')
    md(r"""
*Failure gallery: every drawn episode at its contact moment (rule fixed before the results: first 4 per cell, plus seen-solved-this-failed up to 8; green border = success). Gripper path orange, part (true position) green star:*
""")
    code(f'display(Image(filename=str(ROOT / "{MEDIA}/overview.jpg"), width=900))')
    md(r"""
*Same seed, seen above and the new cell below, four moments (the first episode, lowest index, that seen solved and the cell failed, among those with the seen cell's kitchen; one per platform, chosen by that rule):*
""")
    code(f'display(Image(filename=str(next((ROOT / "{MEDIA}").glob("M_*_strip.jpg"))), width=900))')
    code(f'display(Image(filename=str(next((ROOT / "{MEDIA}").glob("D_*_strip.jpg"))), width=900))')
    md(r"""
*Watch it: the seen mug (left) and the tall-thin mug (right), same seed and kitchen, both cameras, gripper path orange, part green:*
""")
    code(f'display(Video(str(next((ROOT / "{MEDIA}").glob("M_seen_vs_*.mp4"))), embed=True, width=700))')
    md(r"""
**What it found (60 paired episodes per cell, AFFO-16 `steps_48000`).**
- **Gate: not passed.** M passes through `M_tall_thin`: 28 % against seen 57 %, drop +28.3 points, 95 % interval +15.0 to +41.7 (20 episodes only seen solved, 3 only the cell). D does not: `D_heldout_handle` 55 % against 68 %, drop +13.3 points, interval -1.7 to +28.3; `D_handle_small` +8.3 [-3.3, +21.7]. No training was started; the issue is `blocked` with three options (few-instance base about 24 GPU h, switch platform, drop generalisation from the claim).
- **Kitchen pairing (found after the run).** In M, 5 / 7 / 4 episodes of `tall_thin` / `short_wide` / `long_handle` have another layout or style than `M_seen` for the same seed (D: none; cause not verified, probably the sampler redrawing for a bigger object). Keeping only same-kitchen episodes: `M_tall_thin` +29.1 points [+16.4, +41.8] (55 episodes), `M_short_wide` -5.7 [-18.9, +7.5], `M_long_handle` +3.6 [-7.1, +14.3]; the gate verdict does not change. The tables above use all 60.
- **Not every new shape drops.** `M_short_wide` -5.0 points [-18.3, +8.3], `M_long_handle` +3.3 [-8.3, +15.0]. The base also fails 30-40 % of the seen episodes (M 57 %, D 68 %).
- **Failures:** tall-thin mug 43 failures (open end 24, closed on nothing 13, holding 6) against 26 for seen (16, 7, 3); in 42 of 43 the gripper came within 5 cm of the mug's centre. Drawer failures are almost all "kept moving until time ran out" (26 of 27 on held-out handles). Inference: the mug loss is at grasp / carry, not in reaching; the 5 cm test is loose for a mug (centre, not handle).
- **Completability** (30 demonstrations per cell, goal-state check 1.00 in all 7 cells; open-loop replay 0.57-0.97, a weak test): the rule "below 0.8 is excluded" was applied to the goal-state check, not to the replay (a deviation, explained in the doc).
- **Gaps:** no 3D outline of the object and no handle contact point were recorded (the green star is the part's position); the action-chunk length in the gallery is a fitted sketch (correlation 0.26).
""")
    md(r"""
```bash
# repository root of the A6000 server, branch agent/vla-engineer/affo-62; full command list: EXPERIMENTS.md section 25
source envs/server/robocasa365_env.sh; export W=/mnt/nas/xinyizheng/affordance_vla PYTHONPATH=$PWD
"$RC365_PYTHON" scripts/rc365/s4_0_feasibility.py --conditions configs/rc365/s4_0/conditions.yaml --out $W/runs/rc365_category/s4_0_v1/feasibility --mode goal --procs 12
bash scripts/server/submit_queue_job.sh 164 s4_0_eval 20000 1 "cards=0 1 2 3" -- env CKPT=$W/runs/robocasa365_starvla/affo16_base_oft_lora_merged_48000/checkpoints/steps_48000_pytorch_model.pt \
    OUT=$W/runs/rc365_category/s4_0_v1/eval bash $PWD/scripts/rc365/run_s4_0_eval_gpu.sh     # 2.72 h; total with the trials 2.90 GPU h
"$RC365_PYTHON" scripts/rc365/s4_0_run_record.py --run $W/runs/rc365_category/s4_0_v1 --commit $(git rev-parse --short HEAD)
# watch one episode (CPU, seconds): the same seed in two cells side by side
"$RC365_PYTHON" scripts/report/s4_0_watch_episode.py --eval $W/runs/rc365_category/s4_0_v1/eval --cells M_seen M_tall_thin --index 6 --out /tmp/M_seen_vs_tall_thin_06.mp4
```
""")
