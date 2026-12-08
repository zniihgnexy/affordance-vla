"""Build and execute report/experiments/2026-12-08_affordance_stage2_viz.ipynb (AFFO-57, S2 visualisation) and write the figures.

Reads only the data bundle (report/media/weekly_2026_12_07/affordance_stage2_viz/bundle/); no NAS, no GPU, no simulator.
Run from anywhere in the repository on the Mac (env affordance-vla-sim):

    PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH python scripts/report/build_affordance_stage2_viz.py

Options: --no-execute (write the cells only), --no-png (skip the PNG files), --bundle DIR (another bundle, e.g. one exported
with q7_run set to a stage-2 run), --time-limit-min N (fail if building takes longer; default 10).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MEDIA = ROOT / "report/media/weekly_2026_12_07/affordance_stage2_viz"
NOTEBOOK = ROOT / "report/experiments/2026-12-08_affordance_stage2_viz.ipynb"
sys.path.insert(0, str(ROOT / "scripts/report"))
from stage2_viz_text import CELLS  # noqa: E402  (the captions: scripts/report/stage2_viz_text.py)


def build_cells(bundle_rel: str) -> list:
    cells = []
    for kind, text in CELLS:
        text = text.replace("@BUNDLE@", bundle_rel)
        cells.append(
            nbf.v4.new_markdown_cell(text.strip("\n")) if kind == "md" else nbf.v4.new_code_cell(text.strip("\n"))
        )
    return cells


def execute(nb, timeout_s: int) -> None:
    from nbclient import NotebookClient

    NotebookClient(nb, timeout=timeout_s, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(MEDIA / "bundle"))
    ap.add_argument("--no-execute", action="store_true")
    ap.add_argument("--no-png", action="store_true")
    ap.add_argument("--time-limit-min", type=float, default=10.0)
    a = ap.parse_args()
    t0 = time.time()
    bundle = Path(a.bundle).resolve()
    if not a.no_png:
        from affordance_vla.viz.bundle import Bundle
        from affordance_vla.viz.figures import render_all

        paths = render_all(Bundle(bundle), MEDIA)
        print(f"{len(paths)} files in {MEDIA.relative_to(ROOT)} ({time.time() - t0:.0f} s)")
    nb = nbf.v4.new_notebook()
    nb.cells = build_cells(str(bundle.relative_to(ROOT)) if bundle.is_relative_to(ROOT) else str(bundle))
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    if not a.no_execute:
        execute(nb, int(a.time_limit_min * 60))
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK)
    took = (time.time() - t0) / 60
    print(f"wrote {NOTEBOOK.relative_to(ROOT)} in {took:.1f} min")
    if took > a.time_limit_min:
        raise SystemExit(f"took {took:.1f} min, the limit is {a.time_limit_min} min")


if __name__ == "__main__":
    main()
