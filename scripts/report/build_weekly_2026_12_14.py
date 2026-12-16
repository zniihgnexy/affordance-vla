"""Build report/2026-12-14_weekly_review.ipynb, the review of the London week 14 - 20 Dec 2026 (cells only; execute it).

English meeting version (AFFO-86, written 16 Dec): stages 1-5 in one page, stage 6 so far, open questions for the next two weeks. One screen per
section. From the repository root, on the Mac, in the env `affordance-vla-sim` (no GPU, no server):
    export PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH PYTHONPATH=$PWD:$PWD/scripts/report
    python scripts/report/build_weekly_2026_12_14_figures.py
    python scripts/report/build_weekly_2026_12_14.py report/2026-12-14_weekly_review.ipynb
    python -m nbconvert --to notebook --execute --inplace report/2026-12-14_weekly_review.ipynb
    python scripts/report/export_weekly_html.py report/2026-12-14_weekly_review.ipynb /tmp/weekly_review_2026-12-14.html
Images are linked by path (weekly_2026_12_14_media.py). The notebook computes no new experiment number. Sections: intro, 0 - 3 `text_a`; 4 - 9 `text_b`.
"""

import sys
from pathlib import Path

import nbformat as nbf
from weekly_2026_12_14_media import CHECK, SETUP
from weekly_2026_12_14_text_a import glance_cells, intro_cells, map_cells, s61_cells, stand_cells
from weekly_2026_12_14_text_b import compute_cells, maps_cells, next_cells, s62_cells, s63_cells, table_cells

OUT = Path(sys.argv[1])
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))  # noqa: E731

intro_cells(md)
code(SETUP)
for fill in (glance_cells, stand_cells, map_cells, s61_cells, s63_cells, s62_cells, maps_cells):
    fill(md, code)
compute_cells(md)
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
