"""Export an executed weekly-review notebook as one self-contained HTML file (not tracked in git).

    PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH python scripts/report/export_weekly_html.py \
        report/2026-12-07_weekly_review.ipynb /tmp/weekly_review_2026-12-07.html

What it does to the executed notebook: (1) turns every plotly output (`application/vnd.plotly.v1+json`) into an HTML block so that it draws
without a Jupyter extension; (2) renders the notebook with nbconvert (code cells hidden); (3) puts plotly.js into the page once; (4) replaces
every `src="..."` that points into the notebook's folder (images, the video) by a data URI. The page then opens offline in any browser.
"""

from __future__ import annotations

import base64
import mimetypes
import re
import sys
from pathlib import Path

import nbformat
import plotly.graph_objects as go
import plotly.io as pio
from nbconvert import HTMLExporter

PLOTLY_MIME = "application/vnd.plotly.v1+json"


def plotly_to_html(nb) -> int:
    """Replace the plotly outputs of every cell by an HTML output (no plotly.js; it is added once afterwards)."""
    n = 0
    for cell in nb.cells:
        for out in cell.get("outputs", []):
            data = out.get("data", {})
            if PLOTLY_MIME in data:
                fig = go.Figure(data[PLOTLY_MIME])
                data["text/html"] = pio.to_html(fig, include_plotlyjs=False, full_html=False, default_width="100%")
                del data[PLOTLY_MIME]
                data.pop("text/plain", None)
                n += 1
    return n


def inline_sources(html: str, base: Path) -> tuple[str, int]:
    count = 0

    def repl(m: re.Match) -> str:
        nonlocal count
        path = (base / m.group(2)).resolve()
        if not path.is_file():
            return m.group(0)
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        count += 1
        return f'{m.group(1)}="data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"'

    return re.sub(r'(src)="(media/[^"]+)"', repl, html), count


def main(src: Path, dst: Path) -> None:
    nb = nbformat.read(src, as_version=4)
    n3d = plotly_to_html(nb)
    exporter = HTMLExporter(template_name="lab", exclude_input=True, exclude_output_prompt=True)
    html, _ = exporter.from_notebook_node(nb)
    plotly_js = Path(go.__file__).parent.parent / "package_data" / "plotly.min.js"
    html = html.replace("</head>", f"<script>{plotly_js.read_text()}</script></head>", 1)
    html, nfiles = inline_sources(html, src.parent)
    dst.write_text(html)
    print(f"wrote {dst}: {dst.stat().st_size / 1e6:.1f} MB, {n3d} plotly figures, {nfiles} files inlined")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
