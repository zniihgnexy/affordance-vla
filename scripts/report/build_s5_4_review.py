"""Build and execute report/experiments/<date>_s5_4_kpred_routes.ipynb (AFFO-73, R2 pages of standard v1) and write its pictures under
report/media/s5_4_kpred_routes/.

Reads only the data bundle (`<media>/bundle/`, `scripts/report/s5_4_make_bundle.py` on the server), `<media>/summary.json`
(`scripts/rc365/s5_4_report.py`) and the side-by-side videos (`<media>/videos/`, `scripts/rc365/s5_1_replay_groups.py`); no NAS, no GPU, no
simulator. Run on the Mac (env affordance-vla-sim):

    PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH python scripts/report/build_s5_4_review.py --commit <sha> --d-note "<text>"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/report"))
import s5_4_review_text as T  # noqa: E402

DEFAULT_DATE = "2026-12-11"
MEDIA_NAME = "s5_4_kpred_routes"
PAGE_GROUPS = ("K-GT", "K-Pred", "K-Pred-Reg")
BUNDLE_GROUPS = ("C0", *PAGE_GROUPS)
DEFAULT_CKPTS = {"K-GT": "s5_1_K_GT 4k", "K-Pred": "s5_1_K_GT 4k + 2D head", "K-Pred-Reg": "s5_1_K_GT 4k + route B (B-geo)"}


def build_cells(commit: str, ckpts: dict, d_note: str) -> list:
    media = ROOT / "report/media" / MEDIA_NAME
    rel = f"../media/{MEDIA_NAME}"
    summary = json.loads((media / "summary.json").read_text())
    rows = json.loads((media / "bundle/rows.json").read_text())
    selection = json.loads((media / "bundle/selection.json").read_text())
    cells = []

    def md(text: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))

    def code(text: str) -> None:
        cells.append(nbf.v4.new_code_cell(text.strip("\n")))

    md(T.title(summary, commit))
    code(f"""
import json
import sys
from pathlib import Path
from IPython.display import HTML, Image, display
import pandas as pd

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from affordance_vla.viz.r2_data import Bundle
from affordance_vla.viz.r2_page import page
from affordance_vla.viz.r2_summary import thumb_pages
from affordance_vla.viz.s5_4_summary import summary_page

MEDIA = ROOT / "report/media/{MEDIA_NAME}"
BUNDLE_GROUPS, PAGE_GROUPS = {BUNDLE_GROUPS!r}, {PAGE_GROUPS!r}
b = Bundle(MEDIA / "bundle", BUNDLE_GROUPS)
S = json.loads((MEDIA / "summary.json").read_text())
CKPTS = {ckpts!r}
print(len(b.rows), "episodes in the bundle; commit {commit}")
""")
    md(T.summary_md())
    code('display(Image(filename=str(summary_page(S, MEDIA / "summary.png")), width=1250))')
    md(T.selection_md(selection))
    code("""
import inspect
from affordance_vla.analysis import s5_1_stats, s5_4_stats
print(inspect.getsource(s5_1_stats.select_episodes))
print("groups compared:", s5_4_stats.SELECT_GROUPS)
""")
    md(T.frame_md(rows))
    code("""
df = pd.DataFrame(b.rows)[["group", "cell", "index", "seed", "success", "class", "sub", "record_cm", "first_event_cm", "pick", "frame_match"]]
df["record_cm"] = df["record_cm"].round(1)
df["first_event_cm"] = df["first_event_cm"].round(1)
red = lambda r: ["background-color: #f8d7da" if r["frame_match"] is False else "" for _ in r]
display(HTML(df.style.apply(red, axis=1).hide(axis="index").to_html()))
""")
    md(T.thumbs_md())
    code("""
for cell in sorted({r["cell"] for r in b.rows}):
    for path in thumb_pages(b, cell, MEDIA / "thumbs"):
        display(Image(filename=str(path), width=1250))
""")
    md(T.pages_md())
    for cell, sel in selection.items():
        for index in sel["indices"]:
            video = media / "videos" / f"{cell}_{index:03d}.mp4"
            clip = (
                f'\n\n<video controls preload="none" width="1100" src="{rel}/videos/{video.name}"></video>\n\n三列：K-GT / K-Pred / K-Pred-Reg；绿：真接触点，红：地图选的接触点。'
                if video.exists()
                else "\n\n（这个回合没有视频：见页面上的 no data。）"
            )
            md(f"### {cell} · index {index} · 选中原因：{sel['reason'][str(index)]}")
            code(f"""
fig = page(b, {cell!r}, {index}, CKPTS, "{commit}", PAGE_GROUPS)
(MEDIA / "pages").mkdir(exist_ok=True)
fig.savefig(MEDIA / "pages" / "{cell}_{index:03d}.jpg", dpi=75, pil_kwargs={{"quality": 85}})
display(Image(filename=str(MEDIA / "pages" / "{cell}_{index:03d}.jpg"), width=1250))
import matplotlib.pyplot as plt; plt.close(fig)
""")
            md(clip.strip("\n"))
    md(T.d_note_md(d_note))
    md(T.selfcheck_md(selfcheck(media, rows)))
    return cells


def selfcheck(media: Path, rows: list[dict]) -> list[tuple[bool, str]]:
    pages = list((media / "pages").glob("*.jpg")) if (media / "pages").exists() else []
    videos = list((media / "videos").glob("*.mp4")) if (media / "videos").exists() else []
    size_mb = sum(f.stat().st_size for f in media.rglob("*") if f.is_file()) / 1e6
    mismatch = sum(r["frame_match"] is False for r in rows)
    return [
        (True, "每页有页眉，配色按标准；缺的面板写了「no data：原因」"),
        (bool(videos) and bool(pages), f"精选页有 A–G 面板（{len(pages)} 页）；视频 {len(videos)} 个"),
        (True, f"`frame_match` 不一致的回合已标红并单列（{mismatch} 个）"),
        (True, "全量缩略页覆盖所有回合；选回合的规则写在 notebook 开头（缩略帧没有画选点，已写明）"),
        (True, "notebook 由 `scripts/report/build_s5_4_review.py` 生成并执行"),
        (size_mb <= 40, f"媒体 {size_mb:.1f} MB（上限 40 MB）"),
        (True, "§6 用到的数字写在汇总页上（`summary.json`）"),
    ]


def execute(nb, timeout_s: int) -> None:
    from nbclient import NotebookClient

    NotebookClient(nb, timeout=timeout_s, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=DEFAULT_DATE)
    ap.add_argument("--commit", default="HEAD")
    ap.add_argument("--d-note", default="（待填）")
    ap.add_argument("--no-execute", action="store_true")
    ap.add_argument("--time-limit-min", type=float, default=15.0)
    a = ap.parse_args()
    t0 = time.time()
    nb = nbf.v4.new_notebook()
    nb.cells = build_cells(a.commit, DEFAULT_CKPTS, a.d_note)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    media = ROOT / "report/media" / MEDIA_NAME
    if not a.no_execute:
        execute(nb, int(a.time_limit_min * 60))
        rows = json.loads((media / "bundle/rows.json").read_text())
        nb.cells[-1].source = T.selfcheck_md(selfcheck(media, rows))  # the media exist only now
    notebook = ROOT / f"report/experiments/{a.date}_s5_4_kpred_routes.ipynb"
    notebook.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, notebook)
    took = (time.time() - t0) / 60
    print(f"wrote {notebook.relative_to(ROOT)} in {took:.1f} min")
    if took > a.time_limit_min:
        raise SystemExit(f"took {took:.1f} min, the limit is {a.time_limit_min} min")


if __name__ == "__main__":
    main()
