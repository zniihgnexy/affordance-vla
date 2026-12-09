"""Build and execute the proposal briefing of 3 Dec 2026 (report/2026-12-03_proposal_briefing.ipynb).

A short, English, top-down notebook for a project meeting: the problem, the idea (an interaction representation for
action), where the representation comes from, the model, how the actions are trained to use it, how generalisation
is tested, the evidence so far and the next steps. Videos and figures are existing results of the repository; the
two AFFO-20 files (the kitchen plan-following test, still under review on 3 Dec) are copied into
report/media/briefing_2026_12_03/. Videos and images are embedded, so the notebook (and its HTML copy) plays offline.

    python scripts/report/build_briefing_2026_12_03.py            # from the repository root, env affordance-vla-sim
Writes the block-2 figure, the notebook (executed) and report/2026-12-03_proposal_briefing.html.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import nbformat  # noqa: E402
from nbclient import NotebookClient  # noqa: E402
from nbconvert import HTMLExporter  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "report"
MEDIA = REPORT / "media"
OWN = MEDIA / "briefing_2026_12_03"
NOTEBOOK = REPORT / "2026-12-03_proposal_briefing.ipynb"
SPHERE_CROP = (slice(70, 440), slice(440, 820))  # the mug-handle panel at the contact (t0+0) of sphere_3d_r10.png


def representation_figure() -> Path:
    """Block 2: what the representation holds, from three existing results side by side."""
    panels = [
        (MEDIA / "pipeline_overview/v4d_mug_map.png", None,
         "Where: the mug map, carried from\n12 training mugs to an unseen mug"),
        (MEDIA / "pipeline_overview/v4d_knob.png", None,
         "How and what moves after: a knob touch\n(contact, turning direction, turn axis)"),
        (MEDIA / "weekly_2026_11_30/interaction_sphere/sphere_3d_r10.png", SPHERE_CROP,
         "Local 3D geometry at the contact:\nthe interaction sphere (r = 10 cm)"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4))
    for ax, (path, crop, title) in zip(axes, panels):
        image = mpimg.imread(path)
        ax.imshow(image[crop] if crop else image)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    fig.tight_layout()
    out = OWN / "representation_panels.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


def md(text: str) -> nbformat.NotebookNode:
    return nbformat.v4.new_markdown_cell(text.strip())


def video(path: str, width: int = 900) -> nbformat.NotebookNode:
    return nbformat.v4.new_code_cell(f'video("{path}", {width})')


def image(path: str, width: int = 900) -> nbformat.NotebookNode:
    return nbformat.v4.new_code_cell(f'image("{path}", {width})')


SETUP = '''from pathlib import Path

from IPython.display import Image, Video, display

# media paths are relative to report/; this works whether the kernel starts in report/ or in the repository root
REPORT = next(p for p in (Path.cwd(), Path.cwd() / "report", Path.cwd().parent / "report") if (p / "media").is_dir())


def video(path, width=900):
    display(Video(str(REPORT / path), embed=True, width=width, html_attributes="controls loop muted autoplay"))


def image(path, width=900):
    display(Image(str(REPORT / path), width=width))'''


def cells() -> list:
    return [
        md("""
# Affordance VLA: proposal briefing

*Project meeting, 3 December 2026*

**In one sentence.** We want a robot policy (a vision-language-action model, VLA) that knows **where** an object can be
acted on, **how**, and **what moves after the touch**. This *interaction representation* is learned per object category
from exact 3D interactions in simulation, so it carries over to new objects of the same category, and the policy's
actions are trained to execute it.

| # | Section | Status |
|---|---|---|
| 1 | The problem | shown |
| 2 | Core idea: an interaction representation for action | idea |
| 3 | Where the representation comes from | shown |
| 4 | The model | partly built |
| 5 | Training the actions to use it | works on the desk, not yet in the kitchen |
| 6 | How we test generalisation | designed |
| 7 | Evidence so far | |
| 8 | Next steps | |
"""),
        nbformat.v4.new_code_cell(SETUP),
        md("""
## 1 · The problem: the policy copies trajectories, it does not understand the interaction

- A released VLA (starVLA on Qwen3-VL-4B) goes straight from pixels and an instruction to motor commands. Nothing inside
  says *which part of which object* it is about to touch.
- It learns the training layout by heart: move the object, or name a different one, and it fails.

**Released checkpoint, three rollouts on the LIBERO desk.** Left: the training instruction, success. Middle: asked for
another object, it picks the wrong one. Right: the target moved 16 cm, no grasp.
"""),
        video("media/vla_pipeline_demo_rollouts.mp4"),
        md("""
On the LIBERO-PRO test (150 episodes per setting) the released checkpoint succeeds **0 %** of the time when the objects
are moved and **9 %** when the instruction names another object.
"""),
        md("""
## 2 · Core idea: an interaction representation for action

"A world model for action", made concrete. For the object it is about to handle, the model should know

- **where** it can be touched (the contact region),
- **how**: the approach direction and the line the gripper closes along,
- **what moves after the touch**: a drawer slides out, a knob turns about its axis,
- **the 3D geometry around the hand** at the contact (the *interaction sphere*).

It is learned **per object category** (mug, drawer handle, knob, ...), so it transfers to instances never seen in
training. The policy then executes it instead of replaying memorised paths. One grasp = *which object* (language)
× *where and how* (interaction representation) × *how the hand moves* (action head); each part handles one kind of
change.
"""),
        image("media/briefing_2026_12_03/representation_panels.png", 1000),
        md("""
Left: yellow = high score. Middle: red = contact, green = turning direction, cyan = turn axis, orange = the gripper's
own motion. Right: in the gripper's
frame, green = the mug, orange = fingers, magenta = interaction surface, grey = other surfaces.
"""),
        md("""
## 3 · Where the representation comes from: replayed demonstrations in simulation  *(shown)*

We use the RoboCasa365 simulated kitchens (MuJoCo; 2,500 kitchens, 365 tasks). Every demonstration stores the full
simulator state, so we replay it and read the exact 3D interaction: where the fingers closed, along which line, and
which joint moved afterwards.
"""),
        image("media/research_proposal/map_extraction.png", 1000),
        md("""
**Replay of a drawer opening with its interaction sphere** (the surfaces within 10 cm of the gripper).
"""),
        video("media/weekly_2026_11_30/interaction_sphere/demo/pretrain_OpenDrawer_0000_0_r10.mp4", 420),
        md("""
| Result | Number |
|---|---|
| Mug map from 12 training mugs, carried to 5 unseen mugs | 94 % of the real grasps land in the high-score region; closing line within 12° (median) |
| Drawer and cabinet handles, knobs | contact, closing line and motion after the touch are consistent across 50+ kitchens (knob contacts within 2 cm) |
| Interaction sphere, parts, unseen kitchens (picking the right action type by nearest neighbour) | point + direction alone 0.87 · geometry alone 0.67 · **both 0.92** · small learned encoder 0.91 |
| Interaction sphere, parts, predicting the motion after the touch from the approach | error 18–23° with geometry vs 24–31° with point + direction |
| Interaction sphere, graspable objects | preliminary, under review: geometry ahead of point + direction by 15–22 points |

Limit: in the eight tasks used so far, cups and bowls are almost never grasped, so the category test covers mugs only.
"""),
        md("""
## 4 · The model

Gold = open-source starVLA · orange = ours · red dashed = used in training only.
"""),
        image("media/pipeline_overview/v4_model_detail.png", 1000),
        md("""
- **Input:** three camera views (224 px) and the instruction; no robot state.
- **VLM** (Qwen3-VL-4B, open source) with a small adapter (LoRA, < 1 % of the weights) that we train.
- **Interaction head (ours):** reads the VLM's image tokens, scores an 8 × 8 grid of image cells and predicts the
  position inside the cell and the depth, giving a 3D contact. *Today it is coarse: one contact point.* The upgrade
  predicts the full category representation: several feasible grasps, closing direction, motion after the touch,
  finer image features and a second look through the wrist camera.
- **Plan:** the representation turned into a short instruction for the hand (where, from which side, how to close,
  what moves after), kept until the touch is done.
- **Action head** (starVLA's, 16 steps × 12 numbers per query), trained to execute the plan.

**Inside the method (desk):** the orange cell and cross are the predicted contact sent to the action head.
"""),
        video("media/weekly_2026_11_16/ours_plan_overlay.mp4", 700),
        md("""
**Object moved (desk):** the released checkpoint reaches where the object was in training; ours finds it in the image
and follows its plan.
"""),
        video("media/weekly_2026_11_16/swap_released_vs_ours.mp4", 800),
        md("""
## 5 · Training the actions to use it  *(works on the desk, not yet in the kitchen)*

- **Why it is needed.** In ordinary imitation the plan always agrees with the image, so the network can ignore it and
  copy from pixels. Others have reported the same (*Fast Plans, Faithful Actions*).
- **Counterfactual training.** Keep the image, change the plan, and rewrite the action label so the path ends where
  the new plan says. The image alone no longer tells which action is right; only the plan does.

**Desk (LIBERO): it worked.** Dark = the demonstrated path; orange = the same path rewritten to another object.
"""),
        image("media/pipeline_overview/counterfactual.png", 380),
        video("media/plan_following_rollouts.mp4", 1000),
        md("""
With moved plans in training, the gripper reached the moved grasp point in **18 / 18** rollouts, and success on
"pick the other object" rose from **6 / 30 to 19–20 / 30**.

**Kitchen (RoboCasa365, this week): not yet.** Left: correct plan. Right: the plan moved 10 cm (red dot). The gripper
still goes to the real handle.
"""),
        video("media/briefing_2026_12_03/R2_OpenDrawer_true_vs_moved.mp4", 800),
        image("media/briefing_2026_12_03/reach_rates.png", 900),
        md("""
At best 5 / 110 episodes reach the moved contact (within 3 cm). With the correct plan, success is about the same as
the control (76–89 / 160 vs 75–76 / 160). *These numbers are under review.*

**What we change (hypothesis, to be tested):**

| | Kitchen run this week | Proposed |
|---|---|---|
| How the plan is changed in training | contact shifted 5–12 cm in a random direction (85 % of samples), often into empty space | switch the target object, recompute *its* affordance (contact and direction), change the instruction to match |
| Is the plan a real affordance? | often not | always |
| Stops the model from reading only the instruction | no | extra samples: same instruction, another feasible grasp of the same object (mug handle vs rim) |
"""),
        md("""
## 6 · How we test generalisation

**Control policy** (starVLA + LoRA, no interaction representation) on eight kitchen tasks: 46 % with objects seen in
training, 46 % with unseen objects, 51 % in unseen kitchens. One success and one failure per task, 2× speed:
"""),
        video("media/weekly_2026_11_23/videos/base_policy_grid.mp4", 650),
        md("""
Unseen objects are **not** harder for the control (grasping tasks, 300 paired episodes each: 57 % vs 54 %). So this
test cannot show a generalisation gain.
"""),
        image("media/weekly_2026_11_23/base_checks/seen_vs_unseen.png", 850),
        md("""
The tests that can:

1. **Shapes far from training** (long handles, rescaled mugs), where the control fails.
2. **Composite kitchen tasks** never seen as a whole.
3. **The representation itself** on unseen instances: does the predicted contact land on the handle?
4. **Move the plan, does the hand follow?** (the test in section 5).
"""),
        md("""
## 7 · Evidence so far

| Claim | Status | Evidence |
|---|---|---|
| Simulator replay gives exact 3D interaction labels | shown | depth and segmentation re-rendered; 1,647 demonstrations replayed |
| Category maps transfer to unseen mugs | shown | 94 % landing, 12° |
| Motion after the touch (drawers, cabinets, knobs) is consistent | shown | computed from joint axes |
| 3D interaction geometry adds action information beyond a point | partly | parts: +5 points when combined; objects: preliminary |
| Actions follow the plan | desk yes, kitchen no | 18 / 18 vs 5 / 110 |
| The representation can be predicted from images on unseen instances | not tested | |
| Generalisation gain over the control | not tested | needs the tests of section 6 |
"""),
        md("""
## 8 · Next steps

| Step | What | Answers | GPU |
|---|---|---|---|
| 1 | Affordance-grounded counterfactuals (section 5) with ground-truth plans, against this week's random shifts | does the hand follow when every plan is a real affordance? | about 12 h |
| 2 | Upgrade the interaction head: category labels, closing direction, finer features, wrist view | can the representation be predicted from images on unseen instances? | to be costed |
| 3 | Put the interaction sphere into the plan and train the action head to execute it, one layer at a time | does the richer representation beat a single point? | about 30 h |
| 4 | Generalisation tests: hard shapes, composite tasks | the main claim | to be costed |

**Checkpoint at the end of January:** full submission to NeurIPS 2027, or a narrower IROS 2027 paper.
**Compute:** one 48 GB GPU today; multi-GPU access (Isambard-AI) has not been granted.
"""),
    ]


def main() -> None:
    OWN.mkdir(parents=True, exist_ok=True)
    representation_figure()
    notebook = nbformat.v4.new_notebook(cells=cells())
    notebook.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    NotebookClient(notebook, timeout=120, kernel_name="python3", resources={"metadata": {"path": str(REPORT)}}).execute()
    nbformat.write(notebook, NOTEBOOK)
    exporter = HTMLExporter()
    exporter.exclude_input = True
    html, _ = exporter.from_notebook_node(notebook)
    NOTEBOOK.with_suffix(".html").write_text(html)
    print(f"wrote {NOTEBOOK.relative_to(ROOT)} ({NOTEBOOK.stat().st_size / 1e6:.1f} MB) and the HTML copy")


if __name__ == "__main__":
    main()
