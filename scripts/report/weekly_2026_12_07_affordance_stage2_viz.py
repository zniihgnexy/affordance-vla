"""Section of the week-5 review (2026-12-07): what stage 2 trained and learned, as figures (AFFO-57, a sub-issue of AFFO-49).

Imported by the script that assembles the notebook (AFFO-22), which provides `ROOT`, `Image` and `display`. Figures first.
All figures are on real data of the S2-1 heads (AFFO-54) and S1-2's Q7 run (AFFO-53); they are made from the data bundle by
scripts/report/build_affordance_stage2_viz.py, which also writes the standalone notebook
report/experiments/2026-12-08_affordance_stage2_viz.ipynb (captions in Chinese) and the PNG files below.
"""

MEDIA = "report/media/weekly_2026_12_07/affordance_stage2_viz"


def _show(code, name: str, width: int = 900) -> None:
    code(f'display(Image(filename=str(ROOT / "{MEDIA}/{name}.png"), width={width}))')


def affordance_stage2_viz_cells(md, code) -> None:
    """Figures with one or two lines each, then what they show (at most ten lines), then the commands."""
    md(r"""
## 9 · Affordance module, stage 2 in pictures: what the three heads were trained on and what they learned (AFFO-57)

All figures use the same real samples: far30 frames of an unseen kitchen and an unseen instance, seed 0 (green = truth, red = dense head, amber = grid head, blue = regression head). The four type samples (drawer handle, door handle, knob, object) are the first of their type in name order, not picked by result; the dense head misses 3 cm on all four, and the hits are in the gallery.

*What is trained: only the three heads (1.76 M, 2.06 M, 2.47 M parameters) on cached features of the frozen Qwen3-VL-4B; a fixed decoder turns the maps into `interaction_record/v1`.*
""")
    _show(code, "01_overview", 1000)
    md(r"""
*What each cell of the label map tells the loss: demonstrated target = every field, template instance = score and contact position, template faucet and contacts nearer than 0.30 m to a camera = left out, object without a template = IGNORE, the rest = background negative.*
""")
    _show(code, "02_supervision", 950)
    md(r"""
*Layer by layer, one sample per type: rows are the truth and the three heads, both views, columns are score, 3D closing line, approach, contact depth, confidence and the instruction's score (lines and arrows: the 14 strongest cells).*
""")
    for name in ("03_layers_drawer_handle", "04_layers_door_handle", "05_layers_knob", "06_layers_object"):
        _show(code, name, 760)
    md(r"""
*The same scenes in 3D (robot base frame): point cloud, true contact with closing line and approach, every candidate of the three heads (dot size = confidence). An interactive version of the drawer scene is `scene3d_drawer_interactive.html` next to the PNG files.*
""")
    for name in ("07_scene_drawer_close", "08_scene_drawer_wide", "09_scene_object_close"):
        _show(code, name, 1000)
    md(r"""
*Contact-point error of the three heads (CDF, 1 / 2 / 3 cm lines), by part and object category; the share of dense-head targets by failure type; four hits and four misses.*
""")
    for name in ("10_error_cdf", "12_error_failures", "13_gallery"):
        _show(code, name, 900)
    md(r"""
*Training curves of every head and layer, three seeds (from the existing logs, no retraining).*
""")
    _show(code, "14_curves", 1000)
    md(r"""
*Stage 2 of the interface (S2-2, AFFO-55, not yet delivered): the four ways to give the policy a record, and the effect of editing the plan, from S1-2's R2 run (labelled R2 (S1-2); six of the 93 snapshots, all from the training set; where the gripper is outside a view the panel says so).*
""")
    _show(code, "16_routes", 1000)
    _show(code, "17_edit_effect", 560)
    _show(code, "18_edit_gain", 600)
    md(r"""
**What the figures show (unseen kitchen + instance, far30, 541 targets, mean of 3 seeds).**
- **The dense head decodes best but still misses most targets:** 3 cm hit rate 16.0 % (grid 6.2 %, regression 1.2 %); 77 % of its targets get a candidate within 10 cm. Of its 1623 target decodes 26.1 % are "depth wrong" (along the view ray), 23.5 % have no candidate within 10 cm, 22.9 % "position off", 11.5 % "wrong target".
- **Layers:** the dense head's score map is diffuse (many cells above 0.3); the instruction's score is what picks the record. The regression head has no map and, on the four type samples, decodes within 10 cm in two of four.
- **Curves:** training loss keeps falling; the validation loss of the geometry layers stops improving after 20-40 epochs and that of the confidence layer rises after the first 10 epochs, with 654 training frames. Inference: overfitting is one reason for the low hit rate; not tested.
- **Edit effect (R2 (S1-2)):** the policy's action chunk moves toward the edited target (gamma 0.56 [0.44, 0.67]), but a random-direction edit of the same size gives 0.51 [0.42, 0.59]; the gap is 0.05. S2-2's own run is not drawn yet (AFFO-55 has not delivered).
""")
    md(r"""
```bash
# Mac, env affordance-vla-sim; reads only the bundle in report/media/weekly_2026_12_07/affordance_stage2_viz/bundle/ (4.3 MB), about 20 s
PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH python scripts/report/build_affordance_stage2_viz.py
# server, only to re-export the bundle (CPU, reads S2-1 and S1-2 outputs): EXPERIMENTS.md section 21b
python scripts/affordance/s2_viz_export_bundle.py --config configs/affordance/s2_viz.yaml
```
""")
