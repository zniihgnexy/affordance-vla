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
import amap_figs_d as FD
import amap_figs_e as FE
import amap_figs_f as FF
import amap_numbers as N
import amap_numbers_b as NB
import amap_text as T
import amap_text_b as TB
import amap_text_c as TC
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
           ("fig4_across_locations", B.fig_across_locations), ("fig5_downstream", C.fig_downstream),
           ("fig6_handle_contacts", FD.fig_handle_contacts), ("fig7_four_demos", FD.fig_four_demos), ("fig8_rim_shapes", FE.fig_rim_shapes),
           ("fig9_rim_from_depth", FE.fig_rim_from_depth), ("fig10_sim_grasps", FF.fig_sim_grasps),
           ("fig10b_rim_closeup", FF.fig_rim_closeup))  # fmt: skip
# images of earlier reports (cropped by amap_earlier.py) and the figure each follows
AFTER_FIG = {"fig2_across_objects": ("e1_instance_pass_and_fail",), "fig3_from_depth": ("e3_registration_zoom",),
             "fig5_downstream": ("e4_new_demonstration_other_mug", "e5_generation_table"), "fig8_rim_shapes": ("e2_handle_template_on_shapes",)}  # fmt: skip
APPENDIX = ("e6_shift_on_the_handle", "e7_slide_on_the_drawer", "e8_turn_60_fails", "e9_drawer_template")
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
        if fig.layout.width:  # laid out on the notebook's canvas (1100 px) and exported at PNG_W px
            scale = PNG_W / fig.layout.width
            export_png(fig, FIGS / f"{name}.png", PNG_W, round(fig.layout.height * scale), scale)
        else:
            export_png(fig, FIGS / f"{name}.png", PNG_W, PNG_H)
        names.append(name)
        print("figure", name)
    return names


def figure_cells(md, code, name: str, caption: str) -> None:
    code(f'import plotly.io as pio\n\npio.read_json("{T.FIGS}/{name}.json").show()')
    md(f"*{caption}*  Static PNG: `{T.FIGS}/{name}.png`")


def earlier_cell(md, caps: dict, name: str) -> None:
    md(f"![{name}]({TC.EARLIER_DIR}/{name}.png)\n\n*{caps[name]}*")


def table_md(rows) -> str:
    return "| Result | Value | Source | Check |\n|---|---|---|---|\n" + "\n".join(f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows)


def build_notebook(v: dict) -> nbf.NotebookNode:
    caps = TC.earlier_captions(v)
    cells = []
    md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))  # noqa: E731
    code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))  # noqa: E731
    md(T.title(v))
    md(T.summary(v))
    md(TB.summary_b(v))
    sections = (("fig1_template", T.what_the_map_is, "fig1"), ("fig2_across_objects", T.across_objects, "fig2"),
                ("fig3_from_depth", T.from_depth, "fig3"), ("fig4_across_locations", T.across_locations, "fig4"),
                ("fig5_downstream", T.downstream, "fig5"))  # fmt: skip
    for fig_name, text, cap in sections:
        md(text(v))
        figure_cells(md, code, fig_name, T.CAPTIONS[cap])
        for e in AFTER_FIG.get(fig_name, ()):
            earlier_cell(md, caps, e)
    md(T.reuse(v))
    code("import os; os.chdir('media/affordance_map_report')  # the files are here\n" + EX.READER + "os.chdir('../..')  # back to the report folder")
    md("![what the reader cell draws](media/affordance_map_report/reader_check.png)")
    md(T.numbers_intro())
    md(table_md(N.table_rows(v)))
    for text, fig_name, cap in ((TB.handle_grasp, "fig6_handle_contacts", "fig6"), (None, "fig7_four_demos", "fig7"), (TB.rim_template, "fig8_rim_shapes", "fig8"),
                                (TB.rim_from_depth, "fig9_rim_from_depth", "fig9"), (TB.rim_sim, "fig10_sim_grasps", "fig10")):
        if text:
            md(text(v))
        figure_cells(md, code, fig_name, TB.CAPTIONS_B[cap])
        if fig_name == "fig10_sim_grasps":
            figure_cells(md, code, "fig10b_rim_closeup", TC.fig10b_caption())
        for e in AFTER_FIG.get(fig_name, ()):
            earlier_cell(md, caps, e)
    seq = v["rim_sim"]["picks"]["sequence"]
    md(f"![key frames of {seq}](media/affordance_map_report/rim_frames/sequence_{seq}.png)\n\n*{TB.CAPTIONS_B['seq']}* Attempt `{seq}`; side camera above, wrist camera below.")
    md(TB.files_b())
    md(table_md(NB.table_rows_b(v)))
    md(TC.appendix())
    for e in APPENDIX:
        earlier_cell(md, caps, e)
    md(T.command())
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
    return nb


def main() -> None:
    if "--pull" in sys.argv:
        import amap_pull
        import amap_pull_b

        amap_pull.main()
        amap_pull_b.main()
    v = N.numbers() | NB.numbers_b()  # the added sections only add keys
    (D.MEDIA / "numbers.json").write_text(json.dumps(v, indent=1))
    FF.sequence_png(v["rim_sim"]["picks"]["sequence"], D.MEDIA / "rim_frames" / f"sequence_{v['rim_sim']['picks']['sequence']}.png")
    write_figures()
    EX.write_all(D.MEDIA)
    nb = build_notebook(v)
    check_words("notebook", [c["source"] for c in nb["cells"]])
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK)
    print(f"wrote {NOTEBOOK} with {len(nb['cells'])} cells")


if __name__ == "__main__":
    main()
