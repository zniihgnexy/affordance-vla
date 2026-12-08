"""Section of the week-5 review (2026-12-07): the affordance module, S1-1 (AFFO-52 of AFFO-49): dense labels, decoding, round trip.

Imported by the script that assembles the notebook (AFFO-22), which provides `ROOT`, `Image` and `display`.
Every number is copied from docs/vla/2026-12-08_VLA_branch_affordance模块_S1-1.md, which cites the run folder on the NAS
(runs/affordance_module/s1_1_labels_v2/). Figures: report/media/weekly_2026_12_07/affordance_module/, made by
scripts/affordance/draw_overlays.py, make_figures.py, report_tables.py and scene_demo.py.
"""

MEDIA = "report/media/weekly_2026_12_07/affordance_module"
PARTS = ("drawer_handle", "door_handle", "knob", "faucet_handle")
OBJECTS = ("apple", "banana", "corn", "cucumber", "dish_brush", "egg")


def affordance_module_cells(md, code) -> None:
    """What it tests, figures, conclusions (at most ten lines), commands."""
    md(r"""
## 7 · Affordance module, S1-1: dense map labels, deterministic decoding and the round trip (AFFO-52)

**Part of the pipeline it tests.** The core of the plan is a dense per-view *affordance map* (score, closing-direction field cos2θ / sin2θ, depth, instance id, confidence) that is lifted to a 3D point map in the base frame and decoded, deterministically, into the sparse `interaction_record/v1` (contact point p, approach a, closing line ℓ, width, joint axis u, travel, confidence, source, decode log). This step asks, with simulator truth (ORACLE) and CPU only, whether that label format *keeps* the 3D information the record needs: true map → decode → record, compared with the true record. No learned model yet, so nothing here says how well a network can predict these maps.

*Overlays at the label frame (30 steps before contact), two cameras side by side: red = decoded candidate (with the 3D direction layer), green = truth, the heat layer is the score. One per part type:*
""")
    for kind in PARTS:
        code(f'display(Image(filename=str(ROOT / "{MEDIA}/overlays/{kind}_0.png"), width=900))')
    md(r"""
*Objects (pick-and-place, by category): apple, banana, corn, cucumber, dish brush, egg.*
""")
    for obj in OBJECTS:
        code(f'display(Image(filename=str(ROOT / "{MEDIA}/overlays/object_{obj}_0.png"), width=900))')
    md(r"""
*Round trip, contact point and closing line (samples whose true contact projects inside the target in at least one view). Dashed: the thresholds, 0.5 cm and 3°. The 3D-layer bars are at 0.*
""")
    code(f'display(Image(filename=str(ROOT / "{MEDIA}/roundtrip_contact.png"), width=900))')
    code(f'display(Image(filename=str(ROOT / "{MEDIA}/roundtrip_closing.png"), width=900))')
    md(r"""
*One scene end to end (drawer, `pretrain_OpenDrawer_0001`): the decoded record with a source for every field is in `scene/record.json`.*
""")
    code(f'display(Image(filename=str(ROOT / "{MEDIA}/scene/overlay_robot0_agentview_left.png"), width=500))')
    md(r"""
**What it found (871 samples: 320 parts, 551 objects; two cameras; label frame 30 steps before contact).**
- **Pixel resolution, contact point:** median 0.51 cm (556 samples whose contact is inside the target in ≥ 1 view), 0.36 cm when both views see it. Drawer 0.32, door 0.20, knob 0.33 cm meet ≤ 0.5 cm; faucet 0.70 and objects 0.63 cm do not.
- **Closing line from 2D angle + depth loses 3D:** median 10.6° (drawer 0.24°, knob 4.1°, door 23°, faucet 38°); approach 32°. With a 3D undirected direction layer (ℓℓᵀ, 6 channels) the round trip is 0.00° (it stores the line, so this shows the format keeps it, not that a network can predict it).
- **Why, from the decoder:** two views fix the line to < 1° when their back-projected planes differ by ≥ 15° (drawer 33°, knob 18°); a door handle's planes differ by 4.5° and the single-view fallback assumes approach = surface normal, which is 22–52° off (median).
- **16 px cells:** contact 2.33 cm, 1.15 cm with a sub-cell offset; closing 8.3° with 2D + depth.
- **Not in the map:** hinge side (sign right in 57% of door handles) and hinge position (44 cm off when c = p); width, joint type, travel come from per-kind templates (width within 0.02 cm).
- **Only 38% of samples show the contact point in either view** 30 steps before the contact; the tables use the subset where it is inside the target in ≥ 1 view and also give all samples.
- **Interpretability properties testable here:** readable and traceable yes; faithful half (the record follows the map; not whether the policy follows the record); calibrated no (confidence 0.995 whether or not the decode is right, labels are certain); attributable half (which view / rule decided a field).
""")
    md(r"""
```bash
# repository root of the A6000 server, branch agent/vla-engineer/affo-52; W=/mnt/nas/xinyizheng/affordance_vla; R=$W/runs/affordance_module/s1_1_labels_v2
source envs/server/project_env.sh rc365; export PYTHONPATH="$PWD:$PYTHONPATH"
"$RC365_PYTHON" scripts/affordance/gen_labels.py --config configs/affordance/s1_1_labels_v2.yaml       # 871 samples, ~25 min, 12 processes
"$RC365_PYTHON" scripts/affordance/make_splits.py --run $R --write
"$RC365_PYTHON" scripts/affordance/roundtrip.py --run $R                                                # ~5 min
"$RC365_PYTHON" scripts/affordance/report_tables.py --run $R --out $R/roundtrip_v1/report
"$RC365_PYTHON" scripts/affordance/draw_overlays.py --run $R --per 2
python scripts/affordance/scene_demo.py --sample $R/samples/pretrain_OpenDrawer_0001 --templates $R/roundtrip_v1/templates.json --out $R/scene_demo/OpenDrawer_0001
```
""")
