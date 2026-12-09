"""Build report/experiments/2026-12-10_s4_0_failure_gallery.ipynb (cells only; execute it, see below) (AFFO-62, S4-0).

On the A6000 server, in the robocasa365 environment, from the repository root (the notebook reads the run's episode folders
from the NAS; it draws offscreen, no simulator and no window):
    source envs/server/robocasa365_env.sh; export W=/mnt/nas/xinyizheng/affordance_vla
    "$RC365_PYTHON" scripts/report/build_s4_0_gallery.py report/experiments/2026-12-10_s4_0_failure_gallery.ipynb
    "$RC365_PYTHON" -m jupyter nbconvert --to notebook --execute --inplace report/experiments/2026-12-10_s4_0_failure_gallery.ipynb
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
**VLA direction** · RoboCasa365 category generalisation · AFFO-62 (S4-0 of AFFO-49) · 2026-12-10

- **这是什么：** AFFO-16 基础策略在 7 个格子（平台 M = CoffeeSetupMug × 抓杯柄；平台 D = OpenDrawer × 拉开）上的评测，每格 60 个
  同种子配对回合。这本 notebook 把回合里记录的东西画出来：两路相机、夹爪实际走过的路径、被操作部件的位置、每次重规划的动作块。
  **真实的：** 仿真、策略输出的动作块、夹爪轨迹、部件位姿（来自 MuJoCo 状态）。**示意的：** 动作块在图像上的长度（见下面的说明）。
- **图的约定（图上文字用英文）：** cyan = executed gripper path so far; dotted white = path still to come; orange = action chunk of
  the moment (first 8 steps solid = executed before the next query); yellow star = manipulated part (the mug, or the drawer handle);
  tile border green = success, red = fail.
- **动作块的画法（限制）：** 动作块是 16 步的 xyz 动作（基座坐标系，未再归一化），画的是它们按步累加、乘以固定的 0.0046 m/单位、
  再按基座偏航角转到世界系的折线。系数是在 12 个试跑回合上拟合的（相关 0.26，很弱：OSC 控制器对指令跟随很慢），所以
  橙线表示**指令的方向和相对大小，不是夹爪将到达的位置**。原始动作块在每个回合目录的 `chunks.npz`。
- **失败类型：** 沿用 AFFO-16 的规则（`affordance_vla/analysis/rc365_failures.py`）：抓取类任务按回合末夹爪状态分
  `closed_empty / holding / open_end`；开关类按最后 40 % 的末端路径分 `stalled / kept_moving`。这是夹爪做了什么的规则，不是场景里出了什么错的标签。
""")

md("""
## 选取规则（在看任何结果之前定好，写在 `affordance_vla/analysis/s4_0_gallery.py`）
1. 每个格子：按种子顺序的**前 4 个回合**（index 0–3），不管成败；
2. 每个非 seen 格子：**seen 格成功而该格失败**的回合（同一个种子），index 从小到大，**最多 8 个**；
3. 每个被画的非 seen 回合，旁边（上方）画 seen 格同一个种子的回合；
4. 下面的**全回合表**列出每个记录的回合（id、格子、实例/手柄、结果、失败类型、是否画、为什么画），没画的也在表里。

四个时刻：**approach**（夹爪第一次进到离部件 25 cm 内，否则取全程三分之一处）、**contact**（夹爪与部件最近）、
**after contact**（contact 与结束的中点）、**end**。时刻只由记录的轨迹决定，不看结果。
""")

code("""
import json
import os
import sys
from pathlib import Path

from IPython.display import Image, Markdown, display

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "affordance_vla").is_dir())
sys.path.insert(0, str(ROOT))
from affordance_vla.analysis.s4_0_render import markdown_table, read_rows, render_all
from affordance_vla.analysis.s4_0_stats import gate, markdown
from affordance_vla.config import load_config
from affordance_vla.sim.rc365_variants import load_variants

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
EVAL = Path(os.environ.get("S4_0_EVAL", W / "runs/rc365_category/s4_0_v1/eval"))
MEDIA = ROOT / "report/media/s4_0_gallery"
cfg = load_config(ROOT / "configs/rc365/s4_0/eval.yaml", [])
labels = {}
for v in load_variants(ROOT / "configs/rc365/s4_0/conditions.yaml", cfg["cells"]):
    labels.setdefault(v.platform, []).append(v.label)
rows = read_rows(EVAL)
print(f"{len(rows)} episodes in {EVAL.name}; platforms {labels}")
""")

md("## 1. 成功率、配对降幅和关口（从 `episodes.jsonl` 重算）")
code("""
summary = gate(rows, labels)
display(Markdown(markdown(summary)))
""")

md("## 2. 图集总览：每个被画的回合在 contact 时刻的一格")
code("""
result = render_all(EVAL, MEDIA, labels)
print(f"{result['n_drawn']} of {result['n_recorded']} recorded episodes are drawn")
display(Image(filename=str(MEDIA / result["overview"]), width=900))
""")

md("## 3. seen 与新格子并排（同一个种子）：每个被画的非 seen 回合一张，上 seen、下新")
code("""
for platform, cells in labels.items():
    display(Markdown(f"### 平台 {platform}"))
    for pair in (p for p in result["pairs"] if p["cell"] in cells):
        fail = f", failure class {pair['failure']}" if pair["failure"] else ""
        display(Markdown(f"**{pair['cell']} #{pair['index']:02d}** · drawn because: {pair['why']} · seen {pair['seen_outcome']}, "
                         f"this cell {pair['new_outcome']}{fail}"))
        display(Image(filename=str(MEDIA / pair["file"]), width=900))
""")

md("## 4. 全回合表（每个记录的回合，画没画都在）")
code("""
display(Markdown(markdown_table(result["table"])))
""")

reading = READING.read_text() if READING.exists() else "（尚未写：看过图之后补，见 `scripts/report/s4_0_gallery_reading.md`。）"
md("## 5. 图集能看出什么、看不出什么\n\n" + reading)

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, OUT)
print("wrote", OUT)
