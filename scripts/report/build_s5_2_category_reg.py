"""Build and execute report/experiments/2026-12-10_s5_2_category_reg.ipynb (AFFO-71, S5-2 review pack).

Reads the pages and `numbers.json` written by `scripts/affordance/s5_2_figures.py` into
report/media/s5_2_category_reg/ (no NAS, no simulator needed). Run from anywhere in the repository:

    python scripts/report/build_s5_2_category_reg.py

Options: --no-execute (write the cells only), --time-limit-min N (default 10).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = ROOT / "report/experiments/2026-12-10_s5_2_category_reg.ipynb"

INTRO = r"""
# S5-2 路线 B：类别 3D map 配准，加两条路线共用的离线基准（AFFO-71）

按「可视化审核标准 v1」的离线面板：A 输入 → B 配准和贴上去的类别 map（画出三条类别轴）→ C 解码 → D 3D 视图 → E 记录表（模拟器/类别填的字段黄底）。
图上的标注是英文，说明文字是中文。颜色固定：真值绿色，模型（B-geo）红色，计划蓝色，候选灰色。3D 在机器人 base 坐标系，单位 cm 和度。
本 notebook 只读已经画好的页面和 `numbers.json`（`scripts/affordance/s5_2_figures.py` 从服务器 NAS 上的预测文件生成）。

三档：**B-geo**（主档，只读两张深度图，不读任何模拟器实例信息）、**B-oracle**（分割 mask 给出目标的点，配准本身的上界）、**S3-2 头**（参照 i，残差深度头）。
B-vlm（可选，GPU）这一轮没有做。另有参照 ii：真值 map 的往返上限（round trip）。

## 0 · 选页规则（在给基准打分之前写在 `affordance/s5_review.py` 里，脚本选，不手挑）

1. 全部 120 帧（M_seen、M_tall_thin 各 60）都有缩略图；D_seen 60 帧（辅助，抽屉）另有一页，画 S3-2 头。
2. 每个格子，每个主档：种子顺序的前 2 帧；前 2 个「不是命中」的帧；前 2 个「主档和参照在命中与否上不一致」的帧。主档 B-geo 的参照是 S3-2 头；B-oracle 的参照是 B-geo。两档的并集每帧一页，页面头写明为什么选它。
3. 失败类型按固定顺序判定（`viz/s5_failure.py`，在看结果前定下）：没有答案 → 选错簇（拟合轴离真轴 > 4 cm）→ 拟合偏（> 1.5 cm）→ 把手方位偏（> 25°）→ 把手上读数偏。
"""

CELLS = [
    ("md", INTRO),
    (
        "code",
        r"""
import json
from io import BytesIO
from pathlib import Path

import pandas as pd
from IPython.display import Image, Markdown, display
from PIL import Image as PilImage

ROOT = Path.cwd()
while not (ROOT / "report/media").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
M = ROOT / "report/media/s5_2_category_reg"
N = json.loads((M / "numbers.json").read_text())
SC = N["scores"]["M"]["cells"]
LABEL = {"b_geo": "B-geo", "b_oracle": "B-oracle", "s32": "S3-2 head", "roundtrip": "truth-map round trip"}


def show(name, width=1300):
    im = PilImage.open(M / name).convert("RGB")
    im.thumbnail((width, 4000))
    buf = BytesIO()
    im.save(buf, "JPEG", quality=70)
    display(Image(buf.getvalue()))


print("commit of the pages:", N["commit"], "| benchmark:", N["benchmark_commit"])
""",
    ),
    (
        "md",
        r"""
## 1 · 汇总页和数字

两格 × 各档：3 cm 命中率、三类计数（命中 ≤ 3 cm / 偏 3–10 cm / 错 > 10 cm）、没有答案的帧（按「错目标」计）；和 S3-2 头的配对差（10000 次固定种子自助，95 % 区间）。
""",
    ),
    ("code", 'show("summary.jpg")'),
    (
        "code",
        r"""
rows = []
for cell, c in SC.items():
    for t, s in c["summary"].items():
        k = s["counts"]
        rows.append({"cell": cell, "tier": LABEL[t], "n": s["n"], "hit ≤3 cm": k["hit"], "offset 3–10": k["offset"],
                     "wrong >10": k["wrong"], "no answer": s["n_no_record"], "hit rate": round(s["hit3_rate"], 3),
                     "median err cm": round(s["error_cm_median"], 2), "closing° med": round(s["closing_deg_median"], 1),
                     "approach° med": round(s["approach_deg_median"], 1)})
display(pd.DataFrame(rows))
pr = []
for cell, c in SC.items():
    for t, d in c["paired"].items():
        h = d["hit"]
        pr.append({"cell": cell, "tier": LABEL[t], "Δ hit rate (pts) vs S3-2 head": round(100 * h["diff"], 1),
                   "95 % CI": f"[{100 * h['lo']:+.1f}, {100 * h['hi']:+.1f}]"})
display(pd.DataFrame(pr))
""",
    ),
    (
        "md",
        r"""
## 2 · 过线

线（VLA Lead 定）：M_tall_thin 主档 3 cm 命中率 ≥ 50 % 且 错目标（> 10 cm）≤ 10 %。
""",
    ),
    (
        "code",
        r"""
pl = SC["M_tall_thin"]["pass_line"]
for t, r in pl.items():
    s = SC["M_tall_thin"]["summary"][t]
    display(Markdown(f"- **{LABEL[t]}**：命中 {s['hit3_rate']:.1%}，错目标 {s['wrong_rate']:.1%} → {'过线' if r['passed'] else '没过线'}"))
""",
    ),
    (
        "md",
        r"""
## 3 · 全部帧的缩略图

每格是一帧的视图裁剪（取真接触点更靠近图像中心的那个视角），绿点真接触点，红点 B-geo 的接触点，边框颜色是类别：绿 ≤ 3 cm，琥珀 3–10 cm，红 > 10 cm 或没有答案。
""",
    ),
    ("code", 'show("thumbs_M_seen_b_geo.jpg")\nshow("thumbs_M_tall_thin_b_geo.jpg")\nshow("thumbs_D_seen_s32.jpg")'),
    (
        "md",
        r"""
## 4 · 精选回合页（A–E）

页面按选页规则生成，含失败：把手看不见、没有簇能配成杯子、把手上读数偏 3–10 cm。
""",
    ),
    (
        "code",
        r"""
for name, s in N["selection"].items():
    display(Markdown(f"### {name} · 失败类型（B-geo）：{s['type']} · 选它的原因：" + "；".join(f"{t}: {w}" for t, w in s["why"].items())))
    show(s["page"], 1500)
""",
    ),
    (
        "md",
        r"""
## 5 · B-geo 不是命中的帧：类型计数
""",
    ),
    ("code", "display(pd.DataFrame(N['failures']).fillna(0).astype(int))"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-execute", action="store_true")
    ap.add_argument("--time-limit-min", type=float, default=10.0)
    args = ap.parse_args()
    nb = nbf.v4.new_notebook()
    nb.cells = [
        nbf.v4.new_markdown_cell(text.strip("\n")) if kind == "md" else nbf.v4.new_code_cell(text.strip("\n"))
        for kind, text in CELLS
    ]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    if not args.no_execute:
        from nbclient import NotebookClient

        NotebookClient(
            nb,
            timeout=int(args.time_limit_min * 60),
            kernel_name="python3",
            resources={"metadata": {"path": str(ROOT)}},
        ).execute()
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, NOTEBOOK)
    print("wrote", NOTEBOOK.relative_to(ROOT), f"({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
