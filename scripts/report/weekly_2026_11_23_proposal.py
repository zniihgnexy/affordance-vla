"""Section 1b of the week-3 review (2026-11-23): the research proposal (written 26 Nov 2026).

Imported by build_weekly_2026_11_23.py, which owns the notebook and provides `ROOT`, `Image` and `display`.
Facts: RESEARCH_PROPOSAL.md as on `main` (the project lead is editing it; this section links it, never copies its
numbers). Figures: report/media/research_proposal/map_extraction.png and map_in_vla.png (specs and remake commands in
the README of that folder). Both are made of real pictures from the task records, apart from the labelled ideas.
"""

MEDIA = "report/media/research_proposal"


def proposal_cells(md, code) -> None:
    """Two figures first, then a short paragraph with the link."""
    md(r"""
## 1b · Research proposal

Asked for by the project lead on 26 Nov: as simple as possible, about the pipeline, the candidate data sets and how the affordance map is extracted; at most four pages, Markdown, in the repository root. **[`RESEARCH_PROPOSAL.md`](../RESEARCH_PROPOSAL.md)** (English, about 1,800 words). Its two figures:
""")
    code(f'display(Image(filename=str(ROOT / "{MEDIA}/map_extraction.png"), width=1100))')
    md(r"""
*How a demonstration becomes a label, in five steps. All pictures are real: a replayed RoboCasa365 demonstration; demonstrated grasps on a LIBERO mug; two RoboCasa365 mugs as surface points; touch frequency and closing axes on a scanned mug (here from human-hand data, section 5); the planned per-object label on a LIBERO frame.*
""")
    code(f'display(Image(filename=str(ROOT / "{MEDIA}/map_in_vla.png"), width=1100))')
    md(r"""
*Top: at test time the map head becomes a plan and the action head follows it (frames of a real LIBERO-PRO rollout of our model). Bottom: four ways for the plan to reach the action head; A is built on LIBERO, B to D are ideas. This is the comparison AFFO-20 starts on (routes A and D; section 8).*

**What it says, in four lines.** (1) Thesis: affordance helps only when the action is trained to obey it. (2) Three questions: does the action follow a moved plan (obedience), can one map per category be carried to unseen instances, can the model tell which object comes next. (3) RoboCasa365 is the main data set (27 mugs, 22 cups, 22 bowls with held-out instances; demonstrations replay from saved states); LIBERO and LIBERO-PRO connect to earlier results. (4) The map for new instances is carried by nearest-point matching or NDF; routes in the literature are listed with their limits.

**Status.** The proposal text predates the results of 4d and 4e, so its "preliminary evidence" does not include them. The project lead has uncommitted edits to it (question 15 on AFFO-2); this review links the file and does not change it.
""")
