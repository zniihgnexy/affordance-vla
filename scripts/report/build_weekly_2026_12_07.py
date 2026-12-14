"""Build report/2026-12-07_weekly_review.ipynb, the review of the London week 7 - 13 Dec 2026 (cells only; execute it).

English meeting version (AFFO-76, 11 Dec): one running example (`M_tall_thin` #0) told through the pipeline, one big figure per section,
the figures next to the text. From the repository root, on the Mac, in the env `affordance-vla-sim` (no GPU, no server):
    export PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH PYTHONPATH=$PWD:$PWD/scripts/report
    python scripts/report/build_ex000_figures.py                       # the example's figures, once (about 1 min)
    python scripts/report/build_weekly_2026_12_07.py report/2026-12-07_weekly_review.ipynb
    python -m nbconvert --to notebook --execute --inplace report/2026-12-07_weekly_review.ipynb
    python scripts/report/export_weekly_html.py report/2026-12-07_weekly_review.ipynb /tmp/weekly_review_2026-12-07.html
Images and clips are linked by path (weekly_2026_12_07_media.py); the 3D figures are plotly output (T3, R2X, V). The notebook computes no
new experiment number. The Chinese sections of the interim version of 11 Dec stay in `weekly_2026_12_07_{overview,interactive_3d,...}.py`,
unused. Sections: intro + 0 `en_a`; 1 - 5 `en_a`; 6 - 9 `en_b`; 10 - 14 `en_c`.
"""

import sys
from pathlib import Path

import nbformat as nbf
from weekly_2026_12_07_en_a import (
    intro_cells,
    overview_cells,
    s1_1_cells,
    s1_2_cells,
    s2_1_cells,
    s2_2_cells,
    s3_1_cells,
)
from weekly_2026_12_07_en_b import s3_2_cells, s4_0_cells, s4_1_cells, s5_1_cells
from weekly_2026_12_07_en_c import next_cells, s5_2_cells, s5_3_cells, s5_4_cells, table_cells
from weekly_2026_12_07_media import CHECK, SETUP

OUT = Path(sys.argv[1])
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))  # noqa: E731

intro_cells(md)
code(SETUP)
overview_cells(md, code)
for fill in (
    s1_1_cells,
    s1_2_cells,
    s2_1_cells,
    s2_2_cells,
    s3_1_cells,
    s3_2_cells,
    s4_0_cells,
    s4_1_cells,
    s5_1_cells,
    s5_2_cells,
    s5_3_cells,
    s5_4_cells,
):
    fill(md, code)
table_cells(md)
next_cells(md)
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
