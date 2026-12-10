"""Build report/experiments/2026-12-10_s4_0_failure_gallery.ipynb (cells only; execute it, see below) (AFFO-62, S4-0).

On the A6000 server, in the project environment, from the repository root (the notebook reads the run's episode folders
from the NAS; it draws offscreen from the recorded videos, no simulator and no window; about 10 minutes):
    source envs/server/project_env.sh; export W=/mnt/nas/xinyizheng/affordance_vla
    python scripts/report/build_s4_0_gallery.py report/experiments/2026-12-10_s4_0_failure_gallery.ipynb
    python -m jupyter nbconvert --to notebook --execute --inplace report/experiments/2026-12-10_s4_0_failure_gallery.ipynb
Writes its media to report/media/s4_0_gallery/ (tracked). The text of "What the gallery shows" is read from
scripts/report/s4_0_gallery_reading.md, written after the figures were looked at.
"""
import sys
from pathlib import Path

import nbformat as nbf

OUT = Path(sys.argv[1])
READING = Path(__file__).with_name("s4_0_gallery_reading.md")
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))  # noqa: E731

md("""
# S4-0 失败图集：基础策略在难测试集上怎么失败
**VLA direction** · RoboCasa365 category generalisation · AFFO-62 (S4-0 of AFFO-49, review R1) · 2026-12-10

- **这是什么：** AFFO-16 基础策略在 7 个格子（平台 M = CoffeeSetupMug × 抓杯柄；平台 D = OpenDrawer × 拉开）上的评测，每格 60 个
  同种子配对回合。这本 notebook 把回合里记录的东西画出来：两路相机、夹爪实际走过的路径、被操作部件的位置、每次重规划的动作块、夹爪开合。
  依据 AFFO-49 上的「affordance map 可视化审核标准 v1」（R1 的底座行）：每个精选回合一页（页眉 + A + F + G，B–E 写“无数据”）加一段视频，
  再加底座汇总页和覆盖所有回合的缩略页。
- **B–E 为什么是“无数据”：** 底座策略不读 affordance map，也没有记录和计划（S4-0 评的就是底座），所以 B、C、D、E 没有东西可画；
  `frame_match` 同理不适用。这些写在每一页上，不是省略。
- **这次评测没有记录的东西（缺口，写明，不补画）：** 目标物体的 3D 真值轮廓（A 里的细绿线）和杯子把手上的真接触点。
  图里的绿星是**部件的位置**（杯子是杯身中心，抽屉是把手），“夹爪到真接触点的距离”用的就是它。杯子上这个距离比到把手的距离大一截，
  所以对杯子，“到 5 cm 以内”是一个偏宽松的判据。
- **配色和单位：** 绿 = 真值（部件位置）；橙 = 实际夹爪轨迹；蓝 = 动作块（16 步由浅到深）。距离 cm，时间 s（20 Hz）。
  三维量在世界系里算后投影到画面；画面是 `robot0_agentview_left / right`，图上文字用英文。
- **动作块的画法（限制）：** 16 步 xyz 动作（基座系，未再归一化）按步累加、乘以固定的 0.0046 m/单位、按基座偏航角转到世界系。
  系数在 12 个试跑回合上拟合（相关 0.26，很弱：OSC 控制器对指令跟随很慢），所以蓝线表示**指令的方向和相对大小，不是夹爪将到达的位置**。
  原始动作块在每个回合目录的 `chunks.npz`。
- **失败归因（标准的四类，底座适用其中三类）：** *记录错*：不适用（底座没有记录）；*动作没跟上*：夹爪最近也没进到部件 5 cm 内（写出最近距离）；
  *碰到之后出错*：进到过 5 cm 内但回合失败（写出最近距离、步数和 AFFO-16 的末态类 `closed_empty / holding / open_end / stalled / kept_moving`）；
  *其他*：本次没有需要用到的情形。这是夹爪做了什么的规则，不是场景里出了什么错的标签。
""")

md("""
## 选回合的规则（在看任何结果之前定好，写在 `affordance_vla/analysis/s4_0_gallery.py`，回合由脚本选，不是看过结果后手选）
1. **缩略页（所有回合）：** 每个记录的回合一行：输入帧、C（无数据）、4 个关键帧、结果和归因。按格子分页。
2. **精选全页 + 视频（标准第 4 节）：** 每格最多 4 个：按种子顺序的前 2 个；再加 seen 格成功而该格失败的回合（同一个种子，index 从小到大），补到 4 个。
   seen 格只取前 2 个。成功和失败都要有；某格没有，就在页里写明。
3. **并排条带（issue 原要求）：** 每格前 4 个回合，加 seen 成功而该格失败的回合（最多 8 个）；每个非 seen 回合上方画 seen 格同一个种子的回合。
   （精选全页是它的子集。）
4. **评测后补的一条：** “seen 成功而该格失败”只在该格和 seen 格**厨房一致**（layout 和 style 相同）的回合里取；M 平台有 4–7 个回合/格厨房不同（D 没有），
   这些回合如果因为“前 4 个”被画出，原因栏会写 `kitchen differs from seen`。

四个关键帧：**approach**（夹爪第一次进到离部件 25 cm 内，否则取全程三分之一处）、**contact**（夹爪与部件最近）、
**after contact**（contact 之后 1 s，最迟到结束）、**end**。时刻只由记录的轨迹决定，不看结果。
""")

code("""
import json
import os
import subprocess
import sys
from pathlib import Path

from IPython.display import Image, Markdown, display

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "affordance_vla").is_dir())
sys.path.insert(0, str(ROOT))
from affordance_vla.analysis.s4_0_render import (
    markdown_table, read_rows, render_all, render_pages, render_samples, render_summary, render_thumbs)
from affordance_vla.analysis.s4_0_stats import gate, markdown
from affordance_vla.config import load_config
from affordance_vla.sim.rc365_variants import load_variants

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
EVAL = Path(os.environ.get("S4_0_EVAL", W / "runs/rc365_category/s4_0_v1/eval"))
MEDIA = ROOT / "report/media/s4_0_gallery"
MEDIA.mkdir(parents=True, exist_ok=True)
cfg = load_config(ROOT / "configs/rc365/s4_0/eval.yaml", [])
labels = {}
for v in load_variants(ROOT / "configs/rc365/s4_0/conditions.yaml", cfg["cells"]):
    labels.setdefault(v.platform, []).append(v.label)
rows = read_rows(EVAL)
CKPT = Path(json.loads((EVAL / "config.json").read_text())["ckpt"]).name
COMMIT = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
print(f"{len(rows)} episodes in {EVAL.name}; checkpoint {CKPT}; code {COMMIT}; platforms {labels}")
""")

md("## 0. 每个条件一张样例图（同一个种子；只换杯子或把手；M 格有少数回合厨房不同，见结果表下的说明）")
code("""
display(Image(filename=str(MEDIA / render_samples(EVAL, rows, labels, MEDIA)), width=1000))
""")

md("## 1. 底座汇总页：成功率、配对降幅、关口、失败归因（从 `episodes.jsonl` 重算）")
code("""
summary = gate(rows, labels)
display(Markdown(markdown(summary)))
page = render_summary(EVAL, rows, summary, MEDIA)
display(Image(filename=str(MEDIA / page["file"]), width=1100))
display(Markdown("归因计数（每格）：`" + json.dumps(page["attribution"]) + "`"))
""")

md("## 2. 图集总览：每个被画的回合在 contact 时刻的一格")
code("""
result = render_all(EVAL, MEDIA, labels)
print(f"{result['n_drawn']} of {result['n_recorded']} recorded episodes are in the strips")
display(Image(filename=str(MEDIA / result["overview"]), width=900))
""")

md("## 3. 精选全页和视频（标准：页眉 + A + B–E 无数据 + F + G；视频 ≤ 20 s、≤ 5 MB）")
code("""
pages = render_pages(EVAL, rows, labels, MEDIA, CKPT, COMMIT)
for page in pages:
    display(Markdown(f"### {page['cell']} #{page['index']:02d} · {'success' if page['success'] else 'fail'} · "
                     f"selected: {page['why']} · [video]({'../media/s4_0_gallery/' + page['video']})"))
    display(Image(filename=str(MEDIA / page["page"]), width=1000))
""")

md("## 4. seen 与新格子并排（同一个种子）：每个被画的非 seen 回合一张，上 seen、下新")
code("""
for platform, cells in labels.items():
    display(Markdown(f"### 平台 {platform}"))
    for pair in (p for p in result["pairs"] if p["cell"] in cells):
        fail = f", failure class {pair['failure']}" if pair["failure"] else ""
        display(Markdown(f"**{pair['cell']} #{pair['index']:02d}** · drawn because: {pair['why']} · seen {pair['seen_outcome']}, "
                         f"this cell {pair['new_outcome']}{fail}"))
        display(Image(filename=str(MEDIA / pair["file"]), width=900))
""")

md("## 5. 全量缩略页：每个记录的回合一行（按格子分页）")
code("""
thumbs = render_thumbs(EVAL, rows, {(p["cell"], p["index"]): p["why"] for p in pages}, MEDIA)
for path in thumbs:
    display(Markdown(f"### {Path(path).stem}"))
    display(Image(filename=str(MEDIA / path), width=800))
""")

md("## 6. 全回合表（每个记录的回合，画没画都在；`drawn` 指进了并排条带，精选全页是它的子集）")
code("""
display(Markdown(markdown_table(result["table"])))
""")

reading = READING.read_text() if READING.exists() else "（尚未写：看过图之后补，见 `scripts/report/s4_0_gallery_reading.md`。）"
md("## 7. 图集能看出什么、看不出什么\n\n" + reading)

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, OUT)
print("wrote", OUT)
