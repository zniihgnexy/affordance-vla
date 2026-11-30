"""Section 6b of the week-3 review (2026-11-23): seven references on generalising the map (AFFO-17).

Imported by build_weekly_2026_11_23.py, which owns the notebook. Every entry is copied from
docs/vla/2026-11-26_VLA_branch_泛化参考深核.md: sections 2 (what to use per gap), 4 (has anyone moved the plan) and 6
(the acceptance spot-checks, which say which numbers were re-read). Nothing was downloaded or run.
"""


def reference_cells(md) -> None:
    """One table (gap, usable method, cost), then the reading limit and the answer on the moved plan."""
    md(r"""
## 6b · Seven references for the gaps of the map (AFFO-17)

After step 1's labels (4b) four gaps were left: **a** too few cup and bowl demonstrations, **b** a shape far from the sources (`mug_8`), **c** the knob (where to move after touching), **d** how the plan reaches the action head. Decision 10A: read seven papers (DenseMatcher, AffordDP, GAPartNet, FlowBot3D, MimicGen, RT-Affordance, CoA-VLA) for these. Record: `docs/vla/2026-11-26_VLA_branch_泛化参考深核.md`.

| Gap | What can be used | What it costs | Used since |
| --- | --- | --- | --- |
| **a** cup, bowl | RoboCasa's MimicGen configuration (64 of 65 atomic tasks configured) with the task's `obj_groups` set to cup and bowl; or tasks that draw all object kinds (`PickPlaceCounterToCabinet`, `PickPlaceCabinetToCounter`, `PickPlaceCounterToSink`) | simulator and rendering time, needs approval; MimicGen data quality varies (Human300+MG60 51.1 % against Human300 52.5 %, RoboCasa365 paper); inference, not tried | no; postponed by 13A |
| **b** far shape | AffordDP: align the handle part alone (ICP). DenseMatcher: dense correspondence instead of nearest point | ICP: CPU. DenseMatcher: GPU, textured meshes, no licence stated, 384-pixel weights only; later | handle *length* alignment (4c): `mug_8` 0.84 / 10.9°; ICP registration was tried too and left `mug_8` at 0.87 / 20.5° (closing axis over the 20° line) |
| **c** knob | FlowBot3D's flow for a revolute joint, f = (ω × r) / ‖ω × r_max‖: the direction comes from the joint axis, not from the gripper | CPU only, data already replayed | yes (4c) |
| **d** plan to action | RT-Affordance: draw the plan on the input image (our route D). CoA-VLA: text and visual plan through FiLM into the head (between routes B and C) | D: low, projection code exists. FiLM: medium, the new action head is a small MLP | D is part of AFFO-20 |

**Has anyone moved the plan during training and rewritten the action labels?** Of 12 papers checked: **no**, and nobody measures how far the action follows a changed plan on its own. Two change the plan at test time (MolmoAct: a person draws 5 points, 15 trials, 75 % success; GT-VLA: shifts the target by 4–64 pixels). Three more (HAMSTER, Long-Horizon Trace-Conditioned VLA, ReSteer) were read as abstracts only, so "not found" is not "does not exist" (inference).

**How far to trust the numbers.** The papers were read through a web tool that compresses long pages; the numbers were **not** all checked against the PDFs. Checked word for word at acceptance (record, section 6): AffordDP Tables 3 and 4, RT-Affordance Tables I and II, MimicGen's image-policy numbers (80.0 / 90.7 / 75.3) and the D0 generation rate, the whole of MolmoAct and GT-VLA, and the RoboCasa source (class names, defaults, registry). **Second-hand, not checked:** DenseMatcher's numbers, and every number from GAPartNet, FlowBot3D and CoA-VLA. Check them before they go into a paper.
""")
