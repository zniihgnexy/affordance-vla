"""Section of the week-5 review (2026-12-07): the affordance module, S2-1 (AFFO-54 of AFFO-49): three map heads on frozen VLM features.

Imported by the script that assembles the notebook (AFFO-22), which provides `ROOT`, `Image` and `display`.
Every number is copied from docs/vla/2026-12-09_VLA_branch_affordance模块_S2-1_map头对比.md, which cites the run folder on the NAS
(runs/affordance_module/s2_1_labels_v1/ and s2_1_heads_v1/, eval/tables.md). Figures: report/media/weekly_2026_12_07/affordance_heads/,
made by scripts/affordance/s2_1_figures.py (the overlays by s2_1_overlays.py).
"""

MEDIA = "report/media/weekly_2026_12_07/affordance_heads"
HEADS = ("regression", "grid", "dense")
TYPES = ("drawer_handle", "door_handle", "knob", "faucet_handle", "object")


def affordance_heads_cells(md, code) -> None:
    """What it tests, figures, conclusions (at most ten lines), commands."""
    md(r"""
## 8 · Affordance module, S2-1: three map heads on frozen VLM features, Protocol O pass line (AFFO-54)

**Part of the pipeline it tests.** The plan reads a dense affordance map predicted from the image. This step asks which *form* of head learns it best
from the frozen Qwen3-VL-4B vision features of two third-person views plus a frozen instruction embedding: (a) a **regression** head that outputs the
record of the named target directly, (b) a **grid** head with one cell per 28 px (8 x 8, after the 2 x 2 merge, what the language model sees),
(c) a **dense** head with one cell per 14 px (16 x 16, before the merge). All three output the interactable score, the 3D closing line (undirected),
the approach direction, the contact depth along the view ray and a confidence, and each has an instruction-selection output; every output is decoded
by the module's deterministic decoder into `interaction_record/v1`. Nothing else is trained: no VLM fine-tuning, no policy (that is S2-2).
Labels: 1973 samples (S1-1: 871), main frame `far30` = the last step with the gripper >= 30 cm from the demonstrated contact (48 of 1973 fell back to step 0);
`far15` and `lead30` (9 cm) are extra test sets. Trained on 654 frames; 3 seeds.

*3 cm hit rate and the named target ranked first, unseen kitchen and unseen instance, far30 (541 frames; error bars: std over 3 seeds):*
""")
    code(f'display(Image(filename=str(ROOT / "{MEDIA}/hit_rates.png"), width=800))')
    md(r"""
*Overlays, far30, unseen kitchen + instance (the faucet: unseen kitchen), seed 0, the first sample in name order of each type, no picking by result. Both cameras side by side; red = decoded candidate with its confidence, green = demonstrated target, yellow = template targets, the heat is the learned score. One head after the other, the same sample:*
""")
    for head in HEADS:
        for kind in TYPES:
            code(f'display(Image(filename=str(ROOT / "{MEDIA}/overlays/{head}_{kind}_0.jpg"), width=700))')
    md(r"""
*Shortcut check: the same heads, trained on far30, on frames where the hand is nearer (gripper-to-contact median 30, 15, 9 cm).*
""")
    code(f'display(Image(filename=str(ROOT / "{MEDIA}/shortcut.png"), width=800))')
    md(r"""
**What it found (unseen kitchen + instance, far30, 541 frames, mean of 3 seeds).**
- **Protocol O pass line: not passed.** Dense 3 cm hit rate 16.0 % against 6.2 % (grid) and 1.2 % (regression): +9.8 points over grid (95 % bootstrap interval 7.1-12.4), the line is +10; +14.8 over regression. Named target ranked first: dense 62.7 %, grid 44.5 %, regression 20.3 % (chance 14.8 %), so that half passes. The threshold was not changed.
- **Resolution helps and the three seeds agree** (hit rate 1.2 -> 6.2 -> 16.0 %, contact error median 6.4 -> 6.2 -> 4.9 cm, closing line 29.8 -> 28.5 -> 25.9 deg), **but the absolute accuracy is low**: 84 % of the dense head's frames miss the 3 cm ball. It is not the visibility: 92 % of the demonstrated contacts lie on the target in at least one view, and the hit rate there is 16.5 %. Inference: 654 training frames, frozen features and no depth input are the likely cause; no ablation separates them.
- **Seen and unseen are close** (dense 17.3 % on held-out seen samples), so the limit is overall accuracy, not generalisation to new kitchens or instances.
- **Confidence is poorly calibrated**: dense ECE 0.269, rank correlation with the hit 0.11, mean confidence 0.37 while 10 % of the candidates are within 3 cm (grid 0.200, regression 0.106).
- **Shortcut check:** a nearer hand makes the heads worse (dense 16 -> 9 -> 8 %), not better, so there is no sign that they read the gripper; other shortcuts are not excluded.
- **Label round trip (new labels, far30, demonstrated targets, pixel resolution):** contact median 0.22 cm (<= 0.5 cm met); closing line 12.0 deg with 2D angle + depth (the 3 deg line is not met), 0.0 deg with the 3D direction layer, as in S1-1.
- **Interpretability properties testable here:** readable and traceable yes; faithful half; calibrated yes, and it fails; attributable half.
""")
    md(r"""
```bash
# repository root of the A6000 server, branch agent/vla-engineer/affo-54; full command list: EXPERIMENTS.md section 21
source envs/server/project_env.sh; export W=/mnt/nas/xinyizheng/affordance_vla PYTHONPATH="$PWD:$PYTHONPATH:$PWD/scripts/affordance"
"$RC365_PYTHON" scripts/affordance/gen_labels.py --config configs/affordance/s2_1_labels_v1.yaml           # 1973 samples, ~85 min, 12 processes
"$RC365_PYTHON" scripts/affordance/s2_1_build_cache.py --config configs/affordance/s2_1_heads.yaml --workers 12
bash scripts/server/submit_queue_job.sh 164 s2_1_features 16000 1 "cards=0 2 3 1" -- bash $PWD/scripts/affordance/run_s2_1_features_gpu.sh   # 355 s
bash scripts/server/submit_queue_job.sh 164 s2_1_train 16000 1 "cards=0 2 3 1" -- bash $PWD/scripts/affordance/run_s2_1_train_gpu.sh         # 1538 s
"$RC365_PYTHON" scripts/affordance/s2_1_eval.py --config configs/affordance/s2_1_heads.yaml --workers 12
"$RC365_PYTHON" scripts/affordance/s2_1_tables.py --config configs/affordance/s2_1_heads.yaml
"$RC365_PYTHON" scripts/affordance/s2_1_overlays.py --config configs/affordance/s2_1_heads.yaml
"$RC365_PYTHON" scripts/affordance/s2_1_figures.py --config configs/affordance/s2_1_heads.yaml
```
""")
