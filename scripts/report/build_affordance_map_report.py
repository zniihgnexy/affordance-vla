"""Build the affordance-map report (AFFO-79): figures, the two JSON files, and the notebook (cells only; execute it afterwards).

From the repository root, on the Mac (CPU, no server; the inputs are tracked in report/media/affordance_map_report/inputs/):
    python scripts/report/build_affordance_map_report.py            # about 2 minutes; --pull first re-reads the inputs from the server (read-only)
    python -m nbconvert --to notebook --execute --inplace report/2026-12-14_affordance_map_report.ipynb
    python scripts/report/export_weekly_html.py report/2026-12-14_affordance_map_report.ipynb /tmp/affordance_map_report.html   # self-contained, not tracked

It writes report/media/affordance_map_report/figs/fig<k>_*.{json,png} (plotly figure + static PNG, 1800 px wide), the template and registration
files, `numbers.json`, and report/2026-12-14_affordance_map_report.ipynb. `check_words` stops the build if a banned word is in the notebook or a figure.
"""

from __future__ import annotations

import base64
import json
import re
import sys
from pathlib import Path

import amap_data as D
import amap_export as EX
import amap_figs as F
import amap_figs_b as B
import amap_figs_c as C
import amap_numbers as N
import amap_text as T
import nbformat as nbf
import numpy as np
import plotly.graph_objects as go
import plotly.io as pio
from ex000_style import export_png

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "report/2026-12-14_affordance_map_report.ipynb"
FIGS = D.MEDIA / "figs"
PNG_W, PNG_H = 1800, 1000
FIGURES = (("fig1_template", F.fig_template), ("fig2_across_objects", F.fig_across_objects), ("fig3_from_depth", B.fig_from_depth),
           ("fig4_across_locations", B.fig_across_locations), ("fig5_downstream", C.fig_downstream))  # fmt: skip
# words the report must not contain (any case): the project's internal vocabulary
BANNED = re.compile(r"vla|starvla|qwenoft|film|\bC0\b|\bI-GT\b|\bK-GT\b|\bK-Pred\b|\bS\d-\d\b|docs/", re.IGNORECASE)


def strings(obj) -> list[str]:
    """Every string of a nested JSON-like object (figure titles, trace names, texts, ...)."""
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for k, x in obj.items() for s in strings(k) + strings(x)]
    if isinstance(obj, list):
        return [s for x in obj for s in strings(x)]
    return []


def plain(obj):
    """The same JSON-like object with arrays as plain lists (plotly writes numpy data as base64 `bdata`, which no text check can read)."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict) and "bdata" in obj:  # plotly's typed-array form {dtype, bdata[, shape]}
        arr = np.frombuffer(base64.b64decode(obj["bdata"]), dtype=np.dtype(obj["dtype"]))
        if "shape" in obj:
            arr = arr.reshape([int(n) for n in str(obj["shape"]).split(",")])
        return np.round(arr.astype(float), 6).tolist() if arr.dtype.kind == "f" else arr.tolist()
    if isinstance(obj, dict):
        return {k: plain(x) for k, x in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [plain(x) for x in obj]
    return obj


def check_words(label: str, texts: list[str]) -> None:
    bad = [(m.group(0), t[:80]) for t in texts for m in [BANNED.search(t)] if m]
    if bad:
        raise SystemExit(f"banned words in {label}: {bad[:5]}")


def write_figures() -> list[str]:
    FIGS.mkdir(parents=True, exist_ok=True)
    names = []
    for name, make in FIGURES:
        fig = go.Figure(plain(make().to_plotly_json()))
        check_words(name, strings(json.loads(pio.to_json(fig))))
        (FIGS / f"{name}.json").write_text(pio.to_json(fig))
        export_png(fig, FIGS / f"{name}.png", PNG_W, PNG_H)
        names.append(name)
        print("figure", name)
    return names


def figure_cells(md, code, name: str, caption: str) -> None:
    code(f'import plotly.io as pio\n\npio.read_json("{T.FIGS}/{name}.json").show()')
    md(f"*{caption}*  Static PNG: `{T.FIGS}/{name}.png`")


def build_notebook(v: dict) -> nbf.NotebookNode:
    cells = []
    md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))  # noqa: E731
    code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))  # noqa: E731
    md(T.title(v))
    md(T.summary(v))
    sections = (("fig1_template", T.what_the_map_is, "fig1"), ("fig2_across_objects", T.across_objects, "fig2"),
                ("fig3_from_depth", T.from_depth, "fig3"), ("fig4_across_locations", T.across_locations, "fig4"),
                ("fig5_downstream", T.downstream, "fig5"))  # fmt: skip
    for fig_name, text, cap in sections:
        md(text(v))
        figure_cells(md, code, fig_name, T.CAPTIONS[cap])
    md(T.reuse(v))
    code("import os\n\nos.chdir('media/affordance_map_report')  # the two files are here\n" + EX.READER)
    md("![what the reader cell draws](media/affordance_map_report/reader_check.png)")
    md(T.numbers_intro())
    rows = N.table_rows(v)
    table = "| Result | Value | Source | Check |\n|---|---|---|---|\n" + "\n".join(f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows)
    md(table)
    md(T.command())
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
    return nb


def main() -> None:
    if "--pull" in sys.argv:
        import amap_pull

        amap_pull.main()
    v = N.numbers()
    (D.MEDIA / "numbers.json").write_text(json.dumps(v, indent=1))
    write_figures()
    EX.write_all(D.MEDIA)
    nb = build_notebook(v)
    check_words("notebook", [c["source"] for c in nb["cells"]])
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK)
    print(f"wrote {NOTEBOOK} with {len(nb['cells'])} cells")


if __name__ == "__main__":
    main()
