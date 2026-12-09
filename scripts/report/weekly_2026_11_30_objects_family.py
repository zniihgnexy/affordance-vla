"""Section of the week-5 review (2026-11-30): step 1 (5) continued, the 3D interaction descriptor on the object family
(AFFO-36, decision 27A).

Imported by the script that assembles the notebook (AFFO-22), which provides `ROOT`, `Image` and `display`.
Every number is copied from docs/vla/2026-12-02_VLA_branch_第1步_物体族交互描述子.md, which cites the run folders on the
NAS (runs/rc365_interaction/). Figures: report/media/weekly_2026_11_30/objects_family/, made by
scripts/data/rc365_interaction_charts.py, rc365_object_group_chart.py and rc365_interaction_overlay.py.
"""

MEDIA = "report/media/weekly_2026_11_30/objects_family"
STILLS = (
    "pretrain_PickPlaceCounterToSink_0003_0_r10_stills.png",
    "pretrain_PickPlaceCabinetToCounter_0001_0_r10_stills.png",
)


def objects_family_cells(md, code) -> None:
    """What it tests, figures, conclusions (at most ten lines), commands."""
    md(r"""
## 5b · Step 1 (5) continued: the interaction descriptor on objects, not only parts (AFFO-36)

**Part of the pipeline it tests.** Same question as 5, now for the grasp of an object: does the 3D sphere around the gripper say more about the action than the plan's contact point and approach direction? The first run could not tell for objects, because 103 of its 104 pretrain grasps were mug handles. Here the 18 pick-and-place tasks of the full RoboCasa365 data add 2549 grasp events (3157 with the earlier ones; library 1902, queries 1255 from other kitchens and other instances). CPU only, simulator truth (ORACLE).

*Two grouping rules for the action type of an object grasp, and how many events each group has (dotted line: 30).*
""")
    code(f'display(Image(filename=str(ROOT / "{MEDIA}/group_events.png"), width=1000))')
    md(r"""
*A grasp replayed in the simulator with the sphere drawn at t0-20 / -10 / 0 / +10 / +20 steps (green: target surface, light blue: other surfaces, magenta: interaction surface, red: finger contacts).*
""")
    for name in STILLS:
        code(f'display(Image(filename=str(ROOT / "{MEDIA}/demo/{name}"), width=1000))')
    md(r"""
*Checks 1 and 2 by shape class (5 groups; grey: what the plan has, blue: the sphere, orange: a small contrastive encoder).*
""")
    code(f'display(Image(filename=str(ROOT / "{MEDIA}/shape_check12_retrieval.png"), width=1000))')
    code(f'display(Image(filename=str(ROOT / "{MEDIA}/shape_check2_angles.png"), width=1000))')
    code(f'display(Image(filename=str(ROOT / "{MEDIA}/shape_check3_prediction.png"), width=1000))')
    md(r"""
*The same by object category (31 groups).*
""")
    code(f'display(Image(filename=str(ROOT / "{MEDIA}/category_check12_retrieval.png"), width=1000))')
    md(r"""
**What it found (fitted on pretrain only, queries are unseen kitchens and instances).**
- **Objects can be judged now:** shape classes, unseen kitchens, type retrieval S1 0.88 [0.86, 0.90] against 0.66 (point + direction) and 0.73 (point + direction in the object frame); by category 0.64 against 0.54 / 0.55 (31 groups, balanced accuracy only 0.20 against 0.10 / 0.13). The opposite of the parts, where geometry alone lost.
- **Caution:** the shape class is computed from the object's own surface, so part of the shape-class score is geometry predicting geometry; the category result is the cleaner but weaker one.
- **The closing line (grasp axis) gains nothing:** nearest-neighbour error 19° for the sphere, 22° and 9° for point + direction (robot frame, object frame); predicting it from the approach changes 1–2°.
- **From the approach only (t0−10):** event type 0.81–0.86 with the sphere against 0.66–0.74; motion after contact 25–30° off with both together, 27–30° with point + direction alone (little gain).
- **Encoder (pretrain only):** 0.93 [0.91, 0.94] by shape class on unseen kitchens, closing line 28° off (plan only: 22°).
- **No mug-body grasps exist:** all 606 + 33 mug grasps are handle grasps, so handle against body could not be compared.
- **Meaning for the pipeline:** the sphere separates kinds of object grasp better than the plan's four numbers, but not the grasp direction; a map head (B) or a plan (D) that carries it should expect type information, not a better closing line.
""")
    md(r"""
```bash
# repository root of the A6000 server, branch agent/vla-engineer/affo-36; W=/mnt/nas/xinyizheng/affordance_vla
source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
# watch one pick-and-place grasp with the sphere drawn (offscreen, software rendering, ~1-3 min):
"$RC365_PYTHON" scripts/data/rc365_interaction_overlay.py --task PickPlaceCounterToSink --split pretrain --episode 3 --mode stills --radius 0.10 --extract runs/rc365_labels/extract_objects_v1
# checks 1-3, encoder and charts by shape class (category: replace shape by category in the three config names):
PY=/data/xinyizheng/envs/starvla/bin/python
$PY scripts/data/rc365_interaction_check.py   --config configs/rc365_interaction/check_objects_shape.yaml
$PY scripts/data/rc365_interaction_encoder.py --config configs/rc365_interaction/encoder_objects_shape.yaml
$PY scripts/data/rc365_interaction_charts.py  --config configs/rc365_interaction/charts_objects_shape.yaml
```
""")
