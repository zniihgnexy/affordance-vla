"""Build and execute report/experiments/2026-12-09_affordance_R0_review.ipynb (AFFO-65, R0 visual review package) and write
its pictures under report/media/2026-12-09_affordance_R0_review/.

Reads only the data bundle (`<media>/bundle/`, made on the server by `scripts/report/r0_make_bundle.py`) and the replay
pictures and videos (`<media>/replay/`, made on the server by `scripts/rc365/r0_replay_states.py`); no NAS, no GPU, no
simulator, no window. Run from anywhere in the repository on the Mac (env affordance-vla-sim), about 5 minutes:

    PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH python scripts/report/build_r0_review.py

Options: --no-execute (write the cells only), --bundle DIR, --time-limit-min N (fail if building takes longer; default 10).
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/report"))
DATE = "2026-12-09"
MEDIA = ROOT / f"report/media/{DATE}_affordance_R0_review"
WEEKLY_MEDIA = ROOT / "report/media/weekly_2026_12_07/affordance_r0_review"
NOTEBOOK = ROOT / f"report/experiments/{DATE}_affordance_R0_review.ipynb"
REL = f"../media/{DATE}_affordance_R0_review"
import r0_review_text as T  # noqa: E402  (the words: scripts/report/r0_review_text.py)

from affordance_vla.viz.r0_data import Bundle  # noqa: E402
from affordance_vla.viz.r0_map_numbers import map_numbers  # noqa: E402
from affordance_vla.viz.r0_numbers import consistency_stats, summary_numbers  # noqa: E402


def episode_cells(b: Bundle, md) -> None:
    """One section per drawn episode: the page, the video if the episode kept its states, a line of facts."""
    for task in sorted({r["task"] for r in b.table}):
        rows = sorted((r for r in b.table if r["task"] == task and r["drawn"]), key=lambda r: r["index"])
        md(f"### {task}（{len(rows)} 页）")
        for r in rows:
            err = "—" if r["map_error_cm"] is None else f"{r['map_error_cm']:.1f} cm"
            head = f"#### {r['id']} · index {r['index']} · 组 {r['group']} · 地图计划 {'成功' if r['success_map_plan'] else '失败'} / 真值计划 {'成功' if r['success_true_plan'] else '失败'} · 选中点离真值 {err}"
            video = (
                f'\n\n<video controls preload="none" width="640" src="{REL}/replay/{r["id"]}.mp4"></video>\n\n左：地图计划；右：同种子的真值计划。蓝：给策略的接触点；绿：真接触点；橙：夹爪轨迹。'
                if r["has_states"]
                else "\n\n（没有仿真状态：没有视频和关键帧，见页面上的 no data。）"
            )
            md(f"{head}\n\n![{r['id']}]({REL}/pages/{r['id']}.jpg){video}")


def build_cells(b: Bundle, cons: dict | None) -> list:
    cells = []

    def md(text: str) -> None:
        cells.append(nbf.v4.new_markdown_cell(text.strip("\n")))

    def code(text: str) -> None:
        cells.append(nbf.v4.new_code_cell(text.strip("\n")))

    n = summary_numbers(b)
    m = map_numbers(b)
    stats = {k: consistency_stats(v) for k, v in cons.items()} if cons else None
    maps_drawn = any((b.root / "episodes" / r["id"] / "maps.npz").exists() for r in b.table)
    md(T.title(n, stats, maps_drawn))
    code(f"""
import sys
from pathlib import Path
from IPython.display import HTML, Image, display
import pandas as pd

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from affordance_vla.viz.r0_data import Bundle
from affordance_vla.viz.r0_render import render_pages, render_summary, render_thumbs
from affordance_vla.viz.r0_select import A_INDICES, B_CAP, build_table, select

MEDIA = ROOT / "report/media/{DATE}_affordance_R0_review"
b = Bundle(MEDIA / "bundle")
print(len(b.table), "episodes in the bundle; head:", b.index["head"]["checkpoint"], "seed", b.index["head"]["seed"], "; bundle commit", b.index["bundle_commit"])
""")
    md(T.summary_md())
    code("""
S = render_summary(b, MEDIA)
display(Image(filename=str(S["flow"]), width=1250))
""")
    md("**选中的接触点离真值的距离**，80 个回合按任务分开，3 cm 和 10 cm 处画线（× 是这个回合失败，圆点是成功）：")
    code('display(Image(filename=str(S["error"]), width=950))')
    md(
        "**归因**：每个回合恰好属于四类中的一类（记录错 / 记录对但动作没跟上 / 跟上了但没成功 / 成功），「记录错」再分选错目标和位置偏。判据数字写在每页的 G 面板："
    )
    code('display(Image(filename=str(S["attribution"]), width=1100))')
    md(
        "**每个任务一个典型的「地图错」回合**（按种子顺序取第一个，不是挑的）：红星是选中的点，绿星是真接触点，灰点是其他候选。"
    )
    code('display(Image(filename=str(S["typical"]), width=1250))')
    md(T.numbers_md(n, m))
    md(T.selection_md(b.index["rule"]))
    code("""
import inspect
from affordance_vla.viz import r0_select
print(inspect.getsource(r0_select.select))
""")
    code("""
df = pd.DataFrame(b.table)
df["map_error_cm"] = df["map_error_cm"].round(1)
df["map check"] = [("ok" if (c or {}).get("ok") else "NOT MATCHING" if c else "no recompute") for c in df.get("map_check", [None] * len(df))]
cols = ["id", "task", "seed", "index", "success_map_plan", "success_true_plan", "class_label", "map_error_cm", "has_states", "drawn", "group", "frame_match", "map check"]
view = df[cols].rename(columns={"success_map_plan": "map plan ok", "success_true_plan": "true plan ok", "class_label": "attribution", "map_error_cm": "map contact error (cm)", "has_states": "has states", "frame_match": "frame match"})
red = lambda r: ["background-color: #f8d7da" if (r["frame match"] is False or r["map check"] == "NOT MATCHING") else "" for _ in r]
display(HTML(view.style.apply(red, axis=1).hide(axis="index").to_html()))
print("drawn:", int(df["drawn"].sum()), "of", len(df), " | A:", int(df["group"].str.contains("A").sum()), "B:", int(df["group"].str.contains("B").sum()), "(A+B counted in both)")
print("red rows: frame match false or the recomputed map not matching the saved plan:", int((view.apply(red, axis=1).apply(lambda r: r[0] != "")).sum()))
for line in b.index["empty_cells"]:
    print("no success/failure cell:", line)
""")
    md(
        "**没有成功（或没有失败）的格：** "
        + "；".join(b.index["empty_cells"])
        + "。这三个任务的地图计划回合全部失败，所以对它们没有「成功」的对照；真值计划那一边 CoffeeSetupMug 4/10、TurnOnSinkFaucet 6/10 成功，TurnOffStove 连真值计划也是 0/10（F 4k 本身不会这个任务）。"
    )
    if stats:
        md(T.consistency_md(stats))
    if cons and "cuda_bf16_text_model" in cons:
        md(
            "**逐回合比对表（GPU 重算 vs `plans/*.json`，80 行；候选个数、选中候选是否相同、选中点和全部候选的最大误差，毫米；不匹配的行标红）：**"
        )
        code("""
cmp = pd.DataFrame(b.consistency["cuda_bf16_text_model"])[["id", "n_candidates", "n_saved", "same_count", "same_chosen", "chosen_point_diff_mm", "max_point_diff_mm"]]
cmp["match (<= 1 mm)"] = cmp.same_count & cmp.same_chosen & (cmp.chosen_point_diff_mm <= 1.0)
bad = lambda r: ["" if r["match (<= 1 mm)"] else "background-color: #f8d7da" for _ in r]
display(HTML(cmp.style.apply(bad, axis=1).hide(axis="index").to_html()))
print("matching:", int(cmp["match (<= 1 mm)"].sum()), "of", len(cmp), "; largest selected-contact difference (mm):", float(cmp.chosen_point_diff_mm.max()))
""")
    md(T.thumbs_md())
    code("""
TH = render_thumbs(b, MEDIA)
for task, path in TH.items():
    display(Image(filename=str(path), width=1250))
""")
    md(T.pages_md(sum(r["drawn"] for r in b.table)))
    code('PAGES = render_pages(b, MEDIA)\nprint(len(PAGES), "pages written to", MEDIA / "pages")')
    episode_cells(b, md)
    md(T.checklist_md(n, b, m))
    return cells


def execute(nb, timeout_s: int) -> None:
    from nbclient import NotebookClient

    NotebookClient(nb, timeout=timeout_s, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=str(MEDIA / "bundle"))
    ap.add_argument("--no-execute", action="store_true")
    ap.add_argument("--time-limit-min", type=float, default=10.0)
    a = ap.parse_args()
    t0 = time.time()
    b = Bundle(Path(a.bundle))
    nb = nbf.v4.new_notebook()
    nb.cells = build_cells(b, b.consistency)
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    if not a.no_execute:
        execute(nb, int(a.time_limit_min * 60))
        WEEKLY_MEDIA.mkdir(parents=True, exist_ok=True)
        shutil.copy(MEDIA / "summary/flow.png", WEEKLY_MEDIA / "flow.png")
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK)
    took = (time.time() - t0) / 60
    print(f"wrote {NOTEBOOK.relative_to(ROOT)} in {took:.1f} min")
    if took > a.time_limit_min:
        raise SystemExit(f"took {took:.1f} min, the limit is {a.time_limit_min} min")


if __name__ == "__main__":
    main()
