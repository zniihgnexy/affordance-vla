"""Build report/2026-11-30_weekly_review.ipynb, the review of the London week 30 Nov - 6 Dec 2026 (cells only; execute it).

From the repository root, on the Mac, in the env `affordance-vla-sim` (PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH):
    python scripts/report/build_weekly_2026_11_30.py report/2026-11-30_weekly_review.ipynb
    python -m jupyter nbconvert --to notebook --execute --inplace report/2026-11-30_weekly_review.ipynb
Images and clips are linked by path (weekly_2026_11_30_media.py), so the executed notebook stays far below 5 MB. The cells only show
tracked files of report/media/ and the results of the Mac commands (scripts/report/run_mac_commands_2026_11_30.py); nothing
runs on a GPU or on the server, and the notebook computes no new numbers. In English.
Sections: 0 and 1 summary.py, 2 plan_obedience.py (AFFO-20, under review) + plan_obedience_mac.py, 3 interaction_sphere.py (AFFO-32),
4 objects_family.py (AFFO-36, accepted 9 Dec), 5 closed_loop.py (AFFO-34), 6 mac_sim.py (AFFO-24, 25), 7-9 decisions.py, 8 run_on_mac.py.
"""

import re
import sys
from pathlib import Path

import nbformat as nbf
from weekly_2026_11_30_closed_loop import closed_loop_cells
from weekly_2026_11_30_decisions import decision_cells, infrastructure_cells, timeline_cells
from weekly_2026_11_30_interaction_sphere import interaction_sphere_cells
from weekly_2026_11_30_mac_sim import mac_sim_cells
from weekly_2026_11_30_media import CHECK, SETUP
from weekly_2026_11_30_objects_family import objects_family_cells
from weekly_2026_11_30_plan_obedience import plan_obedience_cells
from weekly_2026_11_30_plan_obedience_mac import MEASUREMENT_NOTE, plan_obedience_mac_cells
from weekly_2026_11_30_run_on_mac import run_on_mac_cells
from weekly_2026_11_30_summary import direction_cells, overview_cells

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(sys.argv[1])
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))  # noqa: E731

ACCEPTED_9_DEC = "> **Accepted on 9 Dec 2026** by VLA Lead; the numbers were checked against the task's record."

UNDER_REVIEW = (
    "> **Under review:** delivered, the acceptance by VLA Lead is still open on 6 Dec 2026. The numbers are those of the task's own record "
    "and may change; this mark is removed when VLA Lead reports the acceptance."
)


def section(number: int, title: str, banner: str | None, fill) -> None:
    """A numbered heading, an optional banner, then the module's cells; the module's own heading is demoted to a subheading."""
    md(f"## {number} · {title}" + (f"\n\n{banner}" if banner else ""))
    first = len(cells)
    fill()
    cell = cells[first]
    if cell.cell_type == "markdown":
        cell.source = re.sub(r"^## (\d+[a-z]? · )?", "### ", cell.source, count=1)


code(SETUP)
overview_cells(md, code)
direction_cells(md)
section(2, "Does the action obey the plan? (AFFO-20)", UNDER_REVIEW + "\n" + MEASUREMENT_NOTE, lambda: (
    plan_obedience_cells(md, code), plan_obedience_mac_cells(md, code, ROOT)))
section(3, "3D interaction sphere on parts (AFFO-32)", None, lambda: (
    interaction_sphere_cells(md, code),
    md("""
**On the Mac (offscreen, CPU, ~15 s):** the same picture for one drawer demonstration, drawn by the same script from the Mac's replay
(m14 in section 8; it matches the server's picture at 25.4 dB, the renderers differ slightly):

```bash
bash -c 'source envs/local/rc365_env.sh; export W=$RC365_MAIN PYTHONPATH="$RC365_PYTHONPATH:$PWD"; \\
  "$RC365_PYTHON" scripts/data/rc365_interaction_overlay.py --task OpenDrawer --split pretrain --episode 0 --mode stills --out runs/rc365_demo/sphere'
```
""")))
section(4, "3D interaction sphere on objects (AFFO-36)", ACCEPTED_9_DEC, lambda: (
    objects_family_cells(md, code),
    md("""
**On the Mac:** no command yet for this section. The picture needs the list of grasp events of the 18 pick-and-place tasks
(`runs/rc365_labels/extract_objects_v1` on the server) and the demonstrations of those tasks, of which the Mac has three.
""")))
section(5, "Closed-loop simulator tests on the desk (AFFO-34, part 1)", None, lambda: closed_loop_cells(md, code))
section(6, "RoboCasa365 on the Mac (AFFO-24, AFFO-25)", None, lambda: mac_sim_cells(md, code))
infrastructure_cells(md)
run_on_mac_cells(md, code)
decision_cells(md)
timeline_cells(md)
code(CHECK)

notebook = nbf.v4.new_notebook()
notebook["cells"] = cells
notebook["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(notebook, OUT)
print("wrote", OUT, len(cells), "cells")
