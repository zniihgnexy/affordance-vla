"""Build report/2026-12-07_weekly_review.ipynb, the review of the London week 7 - 13 Dec 2026 (cells only; execute it).

From the repository root, on the Mac, in the env `affordance-vla-sim` (about 20 s):
    export PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH
    python scripts/report/build_weekly_2026_12_07.py report/2026-12-07_weekly_review.ipynb
    python -m nbconvert --to notebook --execute --inplace report/2026-12-07_weekly_review.ipynb
Images and clips are linked by path (weekly_2026_12_07_media.py); the 3D figures of section 1 are plotly output drawn from the
tracked R0 and R2 bundles (viz3d_review.py). Nothing runs on a GPU or on the server, and the notebook computes no new numbers.
Interim version of 11 Dec (VLA Lead); the assembly of 13 Dec (AFFO-22) updates this script and the same notebook.
Sections: 0, 14 overview.py; 1 interactive_3d.py; 2-12 the sections handed in by the tasks of AFFO-49; 13 category_reg.py (AFFO-71).
"""

import re
import sys
from pathlib import Path

import nbformat as nbf
from weekly_2026_12_07_affordance_content import affordance_content_cells
from weekly_2026_12_07_affordance_end_to_end import affordance_end_to_end_cells
from weekly_2026_12_07_affordance_heads import affordance_heads_cells
from weekly_2026_12_07_affordance_injection import affordance_injection_cells
from weekly_2026_12_07_affordance_module import affordance_module_cells
from weekly_2026_12_07_affordance_r0_review import affordance_r0_review_cells
from weekly_2026_12_07_affordance_stage2_viz import affordance_stage2_viz_cells
from weekly_2026_12_07_category_labels import category_labels_cells
from weekly_2026_12_07_category_main import category_main_cells
from weekly_2026_12_07_category_reg import category_reg_cells
from weekly_2026_12_07_category_test_set import category_test_set_cells
from weekly_2026_12_07_interactive_3d import interactive_3d_cells
from weekly_2026_12_07_interface_diagnostics import interface_diagnostics_cells
from weekly_2026_12_07_media import CHECK, SETUP
from weekly_2026_12_07_overview import intro_cells, overview_cells, pending_cells

OUT = Path(sys.argv[1])
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))  # noqa: E731

TASK_SECTIONS = (  # (number, heading, the task's own section module)
    (2, "S1-1：affordance 模块、稠密标签、解码和往返误差（AFFO-52）", affordance_module_cells),
    (3, "S1-2：现有接口的诊断（AFFO-53）", interface_diagnostics_cells),
    (4, "S2-1：三种 map 头（AFFO-54）", affordance_heads_cells),
    (5, "S2-2：计划注入方式（AFFO-55）", affordance_injection_cells),
    (6, "阶段 2 的图（AFFO-57）", affordance_stage2_viz_cells),
    (7, "S3-1：计划里的 3D 内容用上了多少（AFFO-59）", affordance_content_cells),
    (8, "S3-2：从图像出发的端到端闭环（AFFO-60）", affordance_end_to_end_cells),
    (9, "R0 审核包：学出来的 map 在闭环里（AFFO-65）", affordance_r0_review_cells),
    (10, "S4-0：难测试集和底座掉分关口（AFFO-62）", category_test_set_cells),
    (11, "S4-1：类别级标签和配对反事实（AFFO-63）", category_labels_cells),
    (12, "S5-1：类别泛化主实验（AFFO-66，R2）", category_main_cells),
)


def section(number: int, title: str, fill) -> None:
    """A numbered heading, then the module's cells; the module's own `## n ·` heading becomes a subheading."""
    md(f"## {number} · {title}")
    first = len(cells)
    fill(md, code)
    cell = cells[first]
    if cell.cell_type == "markdown":
        cell.source = re.sub(r"^## (\d+[a-z]? · )?", "### ", cell.source, count=1)


intro_cells(md)
code(SETUP)
overview_cells(md)
interactive_3d_cells(md, code)
for number, title, fill in TASK_SECTIONS:
    section(number, title, fill)
category_reg_cells(md, code)
pending_cells(md)
code(CHECK)

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
OUT.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, OUT)
print(f"wrote {OUT} with {len(cells)} cells")
