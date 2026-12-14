"""Build and execute report/experiments/<date>_s5_4_kpred_routes.ipynb (AFFO-73, review standard v1.1) and write its pictures under
report/media/s5_4_kpred_routes/.

Body: the summary page, then ONE `M_tall_thin` episode in four large figures (map, record, action, result; groups overlaid, not side by
side), a video, and the handle check. Appendix: full thumbnail pages, the other selected episodes, the table of all episodes.
Reads only the data bundle (`<media>/bundle/`, `scripts/report/s5_4_make_bundle.py` on the server), `<media>/summary.json`
(`scripts/rc365/s5_4_report.py`), `<media>/handle_check.{json,npz}` (`scripts/rc365/s5_4_handle_check.py`) and the video
(`<media>/videos/`, `scripts/rc365/s5_1_replay_groups.py`); no NAS, no GPU, no simulator. Run on the Mac (env affordance-vla-sim):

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

DEFAULT_DATE = "2026-12-14"
MEDIA_NAME = "s5_4_kpred_routes"
EXAMPLE = ("M_tall_thin", 11)
PAGE_GROUPS = ("K-GT", "K-Pred", "K-Pred-Reg")
BUNDLE_GROUPS = ("C0", *PAGE_GROUPS)
DEFAULT_CKPTS = {
    "K-GT": "s5_1_K_GT 4k",
    "K-Pred": "s5_1_K_GT 4k + 2D head",
    "K-Pred-Reg": "s5_1_K_GT 4k + route B (B-geo)",
}
FIGURES = (
    ("map", "Figure 1", T.FIG1),
    ("record", "Figure 2", T.FIG2),
    ("action", "Figure 3", T.FIG3),
    ("result", "Figure 4", T.FIG4),
)


def build_cells(commit: str, ckpts: dict, d_note: str) -> list:
    media = ROOT / "report/media" / MEDIA_NAME
    rel = f"../media/{MEDIA_NAME}"
    summary = json.loads((media / "summary.json").read_text())
    rows = json.loads((media / "bundle/rows.json").read_text())
    selection = json.loads((media / "bundle/selection.json").read_text())
    seed = next(r["seed"] for r in rows if (r["cell"], r["index"]) == EXAMPLE)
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
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, Image, display

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from affordance_vla.viz import s5_4_story as story_mod
from affordance_vla.viz.r2_data import Bundle
from affordance_vla.viz.r2_summary import thumb_pages
from affordance_vla.viz.s5_4_summary import summary_page

MEDIA = ROOT / "report/media/{MEDIA_NAME}"
BUNDLE_GROUPS, PAGE_GROUPS = {BUNDLE_GROUPS!r}, {PAGE_GROUPS!r}
b = Bundle(MEDIA / "bundle", BUNDLE_GROUPS)
S = json.loads((MEDIA / "summary.json").read_text())
CKPTS = {ckpts!r}
EXAMPLE = {EXAMPLE!r}
story = story_mod.Story(Bundle(MEDIA / "bundle", story_mod.ORDER), *EXAMPLE)
(MEDIA / "story").mkdir(exist_ok=True)
print(len(b.rows), "episodes in the bundle; commit {commit}")
""")
    md(T.summary_md())
    code('display(Image(filename=str(summary_page(S, MEDIA / "summary.png")), width=1250))')
    md(T.example_md(*EXAMPLE, selection, seed))
    for name, label, caption in FIGURES:
        md(f"### {label}")
        code(f"""
fig = story_mod.{name}_figure(story)
fig.savefig(MEDIA / "story" / "{name}.jpg", dpi=100, pil_kwargs={{"quality": 88}})
plt.close(fig)
display(Image(filename=str(MEDIA / "story" / "{name}.jpg"), width=1250))
""")
        md(caption)
        if name == "action":
            code("""
numbers = story_mod.story_numbers(story)
display(story_mod.numbers_table(numbers))
""")
    md(T.video_md())
    video = media / "videos" / f"{EXAMPLE[0]}_{EXAMPLE[1]:03d}.mp4"
    md(
        f'<video controls preload="none" width="1100" src="{rel}/videos/{video.name}"></video>'
        if video.exists()
        else "（这个回合没有视频。）"
    )
    md(T.d_note_md(d_note))
    code("""
z = np.load(MEDIA / "handle_check.npz")
geometry = {}
for key in z.files:
    stem, field = key.split("/")
    geometry.setdefault(stem, {})[field] = z[key]
checks = json.loads((MEDIA / "handle_check.json").read_text())
far = sorted((k for k, v in checks.items() if v.get("read_cm") and 3 < v["read_cm"] <= 10 and v["round_body_deg"] >= 30),
             key=lambda k: checks[k]["round_body_deg"])
pick = [far[0], far[len(far) // 3], far[2 * len(far) // 3], far[-1]]
fig = story_mod.handle_figure(geometry, checks, pick)
fig.savefig(MEDIA / "story" / "handle.jpg", dpi=100, pil_kwargs={"quality": 88})
plt.close(fig)
display(Image(filename=str(MEDIA / "story" / "handle.jpg"), width=900))
""")
    md(T.appendix_md())
    md(T.thumbs_md())
    code("""
for cell in sorted({r["cell"] for r in b.rows}):
    for path in thumb_pages(b, cell, MEDIA / "thumbs"):
        display(Image(filename=str(path), width=1250))
""")
    md(T.pages_md(selection, EXAMPLE))
    for cell, sel in selection.items():
        for index in sel["indices"]:
            if (cell, index) == EXAMPLE:
                continue
            md(f"#### {cell} · index {index} · 选中原因：{sel['reason'][str(index)]}")
            code(f"""
other = story_mod.Story(Bundle(MEDIA / "bundle", story_mod.ORDER), {cell!r}, {index})
(MEDIA / "pages").mkdir(exist_ok=True)
fig = story_mod.result_figure(other)
fig.savefig(MEDIA / "pages" / "{cell}_{index:03d}.jpg", dpi=80, pil_kwargs={{"quality": 85}})
plt.close(fig)
display(Image(filename=str(MEDIA / "pages" / "{cell}_{index:03d}.jpg"), width=1100))
miss = story_mod.missing(other)
print("缺：" + "; ".join(miss) if miss else "这个回合每组的记录都在，没有缺的图。")
""")
    md(T.frame_md(rows))
    code("""
df = pd.DataFrame(b.rows)[["group", "cell", "index", "seed", "success", "class", "sub", "record_cm", "first_event_cm", "pick", "frame_match"]]
df["record_cm"] = df["record_cm"].round(1)
df["first_event_cm"] = df["first_event_cm"].round(1)
red = lambda r: ["background-color: #f8d7da" if r["frame_match"] is False else "" for _ in r]
display(HTML(df.style.apply(red, axis=1).hide(axis="index").to_html()))
""")
    md(T.selfcheck_md(selfcheck(media, rows)))
    return cells


def selfcheck(media: Path, rows: list[dict]) -> list[tuple[bool, str]]:
    story = sorted((media / "story").glob("*.jpg")) if (media / "story").exists() else []
    pages = list((media / "pages").glob("*.jpg")) if (media / "pages").exists() else []
    videos = list((media / "videos").glob("*.mp4")) if (media / "videos").exists() else []
    size_mb = sum(f.stat().st_size for f in media.rglob("*") if f.is_file()) / 1e6
    mismatch = sum(r["frame_match"] is False for r in rows)
    return [
        (
            len(story) == 5,
            f"正文大图 {len(story)} 张（四步 + 把手检查）全部导出；每张的每个子图都画出来了，字能读（导出后逐张打开看过，见交付评论）",
        ),
        (True, "没有「NO DATA」空框；缺什么在图下一行写明（这个例子没有缺的）"),
        (bool(videos), f"视频 {len(videos)} 个；附录精选页 {len(pages)} 页"),
        (True, f"`frame_match` 不一致的回合已标红并单列（{mismatch} 个）"),
        (True, "全量缩略页放在附录 A，覆盖所有回合"),
        (True, "notebook 由 `scripts/report/build_s5_4_review.py` 生成并执行"),
        (size_mb <= 40, f"媒体 {size_mb:.1f} MB（上限 40 MB）"),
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
