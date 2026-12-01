"""Section of the week-5 review (2026-11-30): step 1 (5), the 3D interaction descriptor ("interaction sphere", AFFO-32).

Imported by the script that assembles the notebook (AFFO-22), which provides `ROOT`, `Image` and `display`.
Every number is copied from docs/vla/2026-12-01_VLA_branch_第1步_3D交互描述子.md, which cites the run folders on the
NAS (runs/rc365_interaction/). Figures: report/media/weekly_2026_11_30/interaction_sphere/, made by
scripts/data/rc365_interaction_view3d.py, rc365_interaction_overlay.py, rc365_interaction_charts.py and
rc365_interaction_encoder.py.
"""

MEDIA = "report/media/weekly_2026_11_30/interaction_sphere"
DEMO = f"{MEDIA}/demo"
STILLS = (
    "pretrain_CoffeeSetupMug_0000_0_r10_stills.png",
    "pretrain_OpenDrawer_0000_0_r10_stills.png",
    "pretrain_TurnOffStove_0001_0_r10_stills.png",
    "pretrain_TurnOnSinkFaucet_0000_0_r10_stills.png",
)


def interaction_sphere_cells(md, code) -> None:
    """What it tests, figures, conclusions (at most ten lines), commands."""
    md(r"""
## 5 · Step 1 (5): the 3D interaction around the gripper, as a descriptor for the action (AFFO-32)

**Part of the pipeline it tests.** Today the plan hands the action head one contact point, an approach direction, a closing line and where the gripper moves next; the 3D geometry between gripper and object is thrown away. This step asks, with simulator truth (ORACLE) and CPU only, whether the *sphere of surface around the gripper* (S1 surface, S2 interaction surface, S3 clearance, S4 contacts, S5 motion) says more about the action than those four numbers do. It is the interface the later steps would use (B: a map head that predicts the descriptor; D: a plan that carries it); neither is built here.

*Frame sequence, gripper at t0-20 / -10 / 0 / +10 / +20 steps (0.5 s apart), sphere radius 10 cm.* Green: surface of the target, light blue: everything else, magenta: interaction surface, red: finger-target contacts.
""")
    for name in STILLS:
        code(f'display(Image(filename=str(ROOT / "{DEMO}" / "{name}"), width=1000))')
    md(r"""
*The same sphere in 3D, one event per action type.*
""")
    code(f'display(Image(filename=str(ROOT / "{MEDIA}/sphere_3d_r10.png"), width=1000))')
    md(r"""
*A demonstration with the sphere drawn at every step (drawer).*
""")
    code(
        f'from IPython.display import Video\n'
        f'display(Video(str(ROOT / "{DEMO}/pretrain_OpenDrawer_0000_0_r10.mp4"), embed=True, width=640))'
    )
    md(r"""
*Checks 1–3: does the sphere beat "point + direction"? (grey: only what the plan has; blue: the sphere)*
""")
    code(f'display(Image(filename=str(ROOT / "{MEDIA}/check12_retrieval.png"), width=1000))')
    code(f'display(Image(filename=str(ROOT / "{MEDIA}/check2_angles.png"), width=1000))')
    code(f'display(Image(filename=str(ROOT / "{MEDIA}/check3_prediction.png"), width=1000))')
    md(r"""
*A2: a small contrastive encoder of the sphere, embedding at contact (PCA), by action type; filled: seen, hollow: unseen kitchen or instance.*
""")
    code(f'display(Image(filename=str(ROOT / "{MEDIA}/embedding_s1.png"), width=1000))')
    md(r"""
**What it found (parts: drawer, door, knob, faucet; r = 10 cm; fitted on pretrain only, target kitchens are queries).**
- **Objects cannot be judged:** 103 of 104 pretrain grasps are mug handles, every feature set scores the majority class (0.99). No mug-body, cup or bowl events.
- **Geometry alone is worse than point + direction:** leave-one-kitchen-out type retrieval S1 0.88, S1–S4 0.86, against 0.94 for the plan-only control; on unseen kitchens 0.83 / 0.67 against 0.87.
- **Geometry plus the plan is better:** unseen kitchens S1–S4 + plan 0.92 [0.90, 0.94] against 0.87 [0.84, 0.89] (+5 points).
- **From the approach only (t0−10):** event type 0.93–0.97 with geometry + point + direction against 0.68–0.77 for point + direction; the motion after contact 18–23° off against 24–31°. The closing line gains nothing (it hardly changes during the approach: 1–3° either way).
- **A small contrastive encoder (CPU, pretrain only):** 0.91 [0.89, 0.93] on unseen kitchens, but its closing line is 16–17° off (plan-only: 11°) and its motion 28–38° off; it learned "which part", not the direction. Inference, not a test: the descriptor must keep direction before B and D build on it.
- **Meaning for the pipeline:** the sphere carries something the plan does not (which part, where it moves next), but not enough alone; B and D need objects with more than one grasp type first.
""")
    md(r"""
```bash
# repository root of the A6000 server, branch agent/vla-engineer/affo-32; W=/mnt/nas/xinyizheng/affordance_vla
source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
# watch one demonstration with its interaction sphere drawn (offscreen, software rendering, ~1-3 min; writes stills + mp4):
"$RC365_PYTHON" scripts/data/rc365_interaction_overlay.py --task OpenDrawer --split pretrain --episode 0 --mode video --radius 0.10
# the descriptors of all 1708 events (6 processes, ~2 h), then checks 1-3 (~15 min) and the encoder (A2):
"$RC365_PYTHON" scripts/data/rc365_interaction_extract.py --config configs/rc365_interaction/extract.yaml
/data/xinyizheng/envs/starvla/bin/python scripts/data/rc365_interaction_check.py --config configs/rc365_interaction/check.yaml
/data/xinyizheng/envs/starvla/bin/python scripts/data/rc365_interaction_encoder.py --config configs/rc365_interaction/encoder.yaml
```
""")
