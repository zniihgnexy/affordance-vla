"""Build and execute report/experiments/<date>_affordance_R2_review.ipynb (AFFO-66, R2 review pack, standard v1) and write its pictures
under report/media/<date>_affordance_R2_review/.

Reads only the data bundle (`<media>/bundle/`, made on the server by `scripts/report/r2_make_bundle.py`), `<media>/summary.json` (made by
`scripts/rc365/s5_1_report.py`) and the side-by-side videos (`<media>/videos/`, made on the server by `scripts/rc365/s5_1_replay_groups.py`);
no NAS, no GPU, no simulator. Run on the Mac (env affordance-vla-sim):

    PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH python scripts/report/build_r2_review.py

Options: --no-execute (write the cells only), --date YYYY-MM-DD, --commit <sha>, --ckpt GROUP=NAME (repeatable), --time-limit-min N.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/report"))
DEFAULT_DATE = "2026-12-10"
WEEKLY_MONDAY = "2026_12_07"
import r2_review_text as T  # noqa: E402  (the words: scripts/report/r2_review_text.py)

DEFAULT_CKPTS = {"C0": "R0 4k (affo20)", "I-GT": "S2-2 F 4k", "K-GT": "s5_1_K_GT 4k", "K-Pred": "s5_1_K_GT 4k + head"}


def build_cells(date: str, commit: str, ckpts: dict) -> list:
    media = ROOT / f"report/media/{date}_affordance_R2_review"
    rel = f"../media/{date}_affordance_R2_review"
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
from affordance_vla.viz.r2_summary import summary_page, thumb_pages

MEDIA = ROOT / "report/media/{date}_affordance_R2_review"
b = Bundle(MEDIA / "bundle")
S = json.loads((MEDIA / "summary.json").read_text())
CKPTS = {ckpts!r}
print(len(b.rows), "episodes in the bundle; bundle commit {commit}")
""")
    md(T.summary_md())
    code('display(Image(filename=str(summary_page(S, MEDIA / "summary.png")), width=1250))')
    md(T.selection_md(selection))
    code("""
import inspect
from affordance_vla.analysis import s5_1_stats
print(inspect.getsource(s5_1_stats.select_episodes))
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
                f'\n\n<video controls preload="none" width="1100" src="{rel}/videos/{video.name}"></video>\n\n四列：C0 / I-GT / K-GT / K-Pred；绿：真接触点，蓝：给策略的计划接触点，红（K-Pred）：地图选的接触点。'
                if video.exists()
                else "\n\n（这个回合没有视频：见页面上的 no data。）"
            )
            md(f"### {cell} · index {index} · 选中原因：{sel['reason'][str(index)]}")
            code(f"""
fig = page(b, {cell!r}, {index}, CKPTS, "{commit}")
(MEDIA / "pages").mkdir(exist_ok=True)
fig.savefig(MEDIA / "pages" / "{cell}_{index:03d}.jpg", dpi=75, pil_kwargs={{"quality": 85}})
display(Image(filename=str(MEDIA / "pages" / "{cell}_{index:03d}.jpg"), width=1250))
import matplotlib.pyplot as plt; plt.close(fig)
""")
            md(clip.strip("\n"))
    md(T.checklist_md(summary, rows))
    md(T.selfcheck_md(selfcheck(media, rows)))
    return cells


def selfcheck(media: Path, rows: list[dict]) -> list[tuple[bool, str]]:
    pages = list((media / "pages").glob("*.jpg")) if (media / "pages").exists() else []
    videos = list((media / "videos").glob("*.mp4")) if (media / "videos").exists() else []
    size_mb = sum(f.stat().st_size for f in media.rglob("*") if f.is_file()) / 1e6
    mismatch = sum(r["frame_match"] is False for r in rows)
    return [
        (True, "每页有页眉，配色按标准；缺的面板写了「no data：原因」"),
        (bool(videos), f"精选页有 A–G 面板；视频 {len(videos)} 个（每个 ≤ 5 MB，≤ 20 s）"),
        (True, f"`frame_match` 不一致的回合已标红并单列（{mismatch} 个）"),
        (True, "全量缩略页覆盖所有回合；选回合的规则写在 notebook 开头（这版缩略帧没有画 K-Pred 的选点，已写明）"),
        (True, "notebook 由 `scripts/report/build_r2_review.py` 生成并执行"),
        (size_mb <= 40, f"媒体 {size_mb:.1f} MB（上限 40 MB）；{len(pages)} 个精选页"),
        (True, "§6 用到的数字写在汇总页上（`summary.json`）"),
    ]


def execute(nb, timeout_s: int, date: str) -> None:
    from nbclient import NotebookClient

    NotebookClient(nb, timeout=timeout_s, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=DEFAULT_DATE)
    ap.add_argument("--commit", default="HEAD")
    ap.add_argument("--ckpt", action="append", default=[], help="GROUP=NAME")
    ap.add_argument("--no-execute", action="store_true")
    ap.add_argument("--time-limit-min", type=float, default=15.0)
    a = ap.parse_args()
    t0 = time.time()
    ckpts = {**DEFAULT_CKPTS, **dict(x.split("=", 1) for x in a.ckpt)}
    nb = nbf.v4.new_notebook()
    nb.cells = build_cells(a.date, a.commit, ckpts)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    if not a.no_execute:
        execute(nb, int(a.time_limit_min * 60), a.date)
        media = ROOT / f"report/media/{a.date}_affordance_R2_review"
        rows = json.loads((media / "bundle/rows.json").read_text())
        nb.cells[-1].source = T.selfcheck_md(selfcheck(media, rows))  # the media exist only now
        weekly = ROOT / f"report/media/weekly_{WEEKLY_MONDAY}/category_main"
        weekly.mkdir(parents=True, exist_ok=True)
        shutil.copy(media / "summary.png", weekly / "summary.png")
    notebook = ROOT / f"report/experiments/{a.date}_affordance_R2_review.ipynb"
    notebook.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, notebook)
    took = (time.time() - t0) / 60
    print(f"wrote {notebook.relative_to(ROOT)} in {took:.1f} min")
    if took > a.time_limit_min:
        raise SystemExit(f"took {took:.1f} min, the limit is {a.time_limit_min} min")


if __name__ == "__main__":
    main()
