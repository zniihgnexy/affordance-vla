"""Build and execute report/experiments/<date>_s5_3_point_head.ipynb (AFFO-72, S5-3 review pack, offline).

Reads only `report/media/s5_3_point_head/` (the JPEGs of `scripts/affordance/s5_3_review_figures.py`, `selection.json`,
`scores.json`, `notes.md`); no NAS, no GPU, no simulator. Run on the Mac (env affordance-vla-sim):

    PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH python scripts/report/build_s5_3_point_head.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
MEDIA = "report/media/s5_3_point_head"
NOTEBOOK = ROOT / "report/experiments/2026-12-11_s5_3_point_head.ipynb"

CELLS = [
    (
        "md",
        """# S5-3 route A: affordance map head on the point cloud (offline review pack)

AFFO-72. Two depth views are lifted to a base-frame point cloud; a small point network predicts a per-point score,
closing line, approach direction and an instruction score; the S4-1 decoding rule writes `interaction_record/v1`
(source `pred:pointmap`). Scored on AFFO-71's offline benchmark. Everything below is read from
`report/media/s5_3_point_head/`. Colours (standard v1 section 1): truth green, model red, rejected candidates grey,
filled-from-truth yellow. 3D is the robot base frame; cm and degrees. No policy runs offline, so panels F, G and the
video do not exist (stated on every page).""",
    ),
    (
        "md",
        """## Which frames get a page (rule fixed before any picture was looked at)

All frames of each cell are on the thumbnail pages. A round page is drawn for, per cell: the first 2 frames in index
order; the first frame of each class that is not a hit; the first frame the main model gets wrong and the S3-2 head hits
(and the reverse). At most 6 per cell. `select_rounds` in `affordance_vla/viz/point_pages.py` picks them from the scored
rows.""",
    ),
    (
        "code",
        """import json
from pathlib import Path
import pandas as pd
from IPython.display import Image, Markdown, display
M = Path("@MEDIA@")
sel = json.loads((M / "selection.json").read_text())["picks"]
display(pd.DataFrame([{**p, "roles": "; ".join(p["roles"]), "missing_in_cell": "; ".join(p["missing_in_cell"])} for p in sel]))""",
    ),
    (
        "code",
        """scores = json.loads((M / "scores.json").read_text())
rows = []
for cell, e in scores["cells"].items():
    for m, s in e["summary"].items():
        rows.append({"cell": cell, "method": m, "n": s["n"], "hit<=3cm": round(s["hit3_rate"], 3),
                     "offset 3-10": s["counts"]["offset"], "wrong >10": s["counts"]["wrong"],
                     "no record": s["n_no_record"], "median err cm": s["error_cm_median"]})
display(pd.DataFrame(rows))
pl = {c: e["pass_line"] for c, e in scores["cells"].items() if "pass_line" in e}
display(Markdown("Pass line (registered): " + json.dumps(pl)))
pr = [{"cell": c, "method": m, "metric": k, **{x: round(v[x], 3) for x in ("diff", "lo", "hi")}}
      for c, e in scores["cells"].items() for m, p in e["paired"].items() for k, v in p.items() if v]
display(pd.DataFrame(pr))""",
    ),
    ("code", 'display(Image(str(M / "summary.jpg")))'),
    (
        "code",
        """for cell in scores["cells"]:
    display(Markdown(f"### Thumbnails: {cell}"))
    display(Image(str(M / f"thumbs_{cell}.jpg")))""",
    ),
    (
        "code",
        """for p in sel:
    display(Markdown(f"### {p['name']}  ({p['cls']}; {'; '.join(p['roles'])})"))
    display(Image(str(M / "pages" / f"round_{p['name']}.jpg")))""",
    ),
    ("code", 'notes = M / "notes.md"\ndisplay(Markdown(notes.read_text() if notes.exists() else "(no notes)"))'),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-execute", action="store_true")
    ap.add_argument("--time-limit-min", type=float, default=10.0)
    a = ap.parse_args()
    nb = nbf.v4.new_notebook()
    nb.cells = [
        (nbf.v4.new_markdown_cell if k == "md" else nbf.v4.new_code_cell)(t.replace("@MEDIA@", MEDIA).strip("\n"))
        for k, t in CELLS
    ]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    if not a.no_execute:
        from nbclient import NotebookClient

        NotebookClient(
            nb, timeout=int(a.time_limit_min * 60), kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}
        ).execute()
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK)
    print(f"wrote {NOTEBOOK.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
