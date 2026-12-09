"""Build and execute report/experiments/2026-12-10_s4_1_category_review.ipynb (AFFO-63, S4-1 review pack R1).

Reads the pages and `numbers.json` written by `scripts/affordance/s4_1_review_figures.py --stage pages` into
report/media/s4_1_category/ (no NAS, no simulator needed here). Run from anywhere in the repository (env affordance-vla-sim):

    PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH python scripts/report/build_s4_1_category_review.py

Options: --no-execute (write the cells only), --time-limit-min N (default 10).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/report"))
from build_s4_1_category_text import CELLS  # noqa: E402

NOTEBOOK = ROOT / "report/experiments/2026-12-10_s4_1_category_review.ipynb"


def build_cells() -> list:
    return [
        nbf.v4.new_markdown_cell(text.strip("\n")) if kind == "md" else nbf.v4.new_code_cell(text.strip("\n"))
        for kind, text in CELLS
    ]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-execute", action="store_true")
    ap.add_argument("--time-limit-min", type=float, default=10.0)
    args = ap.parse_args()
    nb = nbf.v4.new_notebook()
    nb.cells = build_cells()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    if not args.no_execute:
        from nbclient import NotebookClient

        NotebookClient(
            nb, timeout=int(args.time_limit_min * 60), kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}
        ).execute()
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK)
    print("wrote", NOTEBOOK.relative_to(ROOT), f"({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
