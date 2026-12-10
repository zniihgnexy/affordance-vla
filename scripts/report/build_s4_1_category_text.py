"""Cells of the S4-1 review notebook (AFFO-63, R1 of the visualisation standard v1): Chinese text, English figure labels.

Each entry is ("md", text) or ("code", source). The code cells read `report/media/s4_1_category/numbers.json` and the
JPEG pages written by `scripts/affordance/s4_1_review_figures.py --stage pages`.
"""

MEDIA = "report/media/s4_1_category"

CELLS = [
    (
        "md",
        r"""
# S4-1 类别级标签和类别级配对反事实：R1 审核包（AFFO-63）

本 notebook 是按「affordance map 可视化审核标准 v1」做的 R1 页面：每个测试实例一页，每类反事实若干页，外加全部样本的缩略图总表。
所有图上的标注是英文，说明文字是中文。颜色固定：真值绿色，类别标签（模型）红色，抓取器轨迹橙色，未选中灰色，由真值填充的字段黄底。
三维图在机器人 base 坐标系，单位 cm 和度，箭头 5 cm。数据全部读自服务器 NAS 上的运行目录，本 notebook 只读已经画好的页面和 `numbers.json`。

## 0 · 选择规则（在看任何结果之前写下，生成页面的脚本里是同一段）

1. **实例页：** `--split target` 里每个实例（5 个目标杯子；7 个目标把手型号）各一页。页里画该实例按回合编号顺序的**前 4 个**演示，第一个画全（两个相机 × 标签行 / 真值行 × 五层），其余三个只画左相机叠加。不按好坏挑选。
2. **反事实页：** 每个平台、每个变体类型（(b) 同实例另一抓取：杯子 `azimuth_deg`、`shift_m`，抽屉 `slide_m`；(a) 同场景换同类另一个实例：杯子 `swap_mug`，抽屉 `swap_handle`），按（源回合，变体）顺序，**前 2 个保留样本**和**前 2 个失败尝试**。某格子没有失败（或没有保留）时，页面上写明「该格没有」。
3. **总表：** 下面第 2 节列出全部实例、全部样本，标明哪些画了、哪些没画；缩略图页覆盖全部保留样本。
4. **S4-0 场景实例页（第二轮）：** S4-0 的每个新形状各一页（杯子 `tall_thin`、`short_wide`、`long_handle`；抽屉 `handle_small`、`handle_large`、没有演示的 6 个把手型号 `CabinetHandle020/022/036/037/040/041`）加每个平台一个见过的实例（`M_seen`、`D_seen`）；每页画该单元按种子顺序（`episode_seed(4000, task, i)`）的前 4 个场景，第一个画全。这些场景没有演示，真值行写「无数据：没有示范」。
5. 抽样种子：反事实样本编号由 `seed 4101 × 100000 + 源回合` 固定，回放是确定的。
""",
    ),
    (
        "md",
        r"""
## 审核清单（给成员）

- [ ] **7 新实例：** 标签的接触区域落在把手上；闭合轴与把手对齐；该实例着陆率 ≥ 0.8、闭合轴中位数 ≤ 20°（实例页顶部「transfer」行；抽屉按 AFFO-15 的指标不达标，见 2.2）。
- [ ] **S4-0 新形状（无演示）：** 标签的接触点在实例表面上、落在把手部位；闭合线与把手长轴夹角接近 90°（夹爪横跨把手）；抽屉：标签运动方向与场景滑轨方向夹角接近 0°、打开方向符号对（第 5 节表和各页底部的数字）。
- [ ] **8 反事实：** 记录已移到新位置（配对页两张记录表逐字段对比，来源列）；已验证回放完成任务（页面上的 KEPT 行：环境成功步数、回放状态偏差）；各类生成成功率见第 4 节。
- [ ] 每页页头有：编号、任务、条件、实例名、分组、种子、提交、结果。
- [ ] 缺失的面板写明「无数据：原因」，没有空白面板。
- [ ] 颜色固定、三维图单位正确（cm 和度）。
""",
    ),
    (
        "code",
        r"""
import json
from pathlib import Path
import io

from IPython.display import Image, Markdown, display
from PIL import Image as PilImage

ROOT = Path.cwd()
while not (ROOT / "report/media").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
M = ROOT / "report/media/s4_1_category"


def show(path, width):
    # re-encoded as JPEG (max 1300 px wide) so that the notebook stays a few MB; the full pages are in report/media/s4_1_category/
    im = PilImage.open(path).convert("RGB")
    im.thumbnail((1300, 4000))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=68)
    display(Image(data=buf.getvalue(), format="jpeg", width=width))
N = json.loads((M / "numbers.json").read_text())

def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    display(Markdown("\n".join(out)))
""",
    ),
    (
        "md",
        r"""
## 1 · 标签覆盖（预训练演示，逐帧）

类别级标签 `category:mug_handle`（杯子 × 抓把手）、`category:drawer_handle`（抽屉 × 拉开）覆盖全部预训练演示的每一步：每步有类别标签在 base 系下的接触点、闭合线、接近方向和运动方向。
""",
    ),
    (
        "code",
        r"""
def cov_rows(key):
    return [[t, c.get("demos_in_bundle", "—"), c["demos_with_event"], c["demos_labelled"], f"{c['steps_labelled']} / {c['steps']}",
             f"{c['step_coverage']:.3f}", f"{c['label_to_demo_contact_cm_median']:.2f}", c["failed"]] for t, c in N.get(key, {}).items()]

head = ["task", "demos in bundle", "demos with a grasp event", "demos labelled", "steps labelled / steps", "step coverage", "label-demo contact median (cm)", "failed"]
display(Markdown("**预训练演示（全部）**"))
md_table(head, cov_rows("coverage"))
display(Markdown("**目标划分（每个实例只标前 4 个演示，供实例页用）**"))
md_table(head, cov_rows("coverage_target"))
""",
    ),
    (
        "md",
        r"""
## 2 · 迁移检验：每个测试实例一页

### 2.1 总表：全部实例，标明哪些画了页

标签与演示真值的距离（cm）、闭合线夹角（度）取页面画出的前 4 个演示的中位数。着陆率、闭合轴误差来自 `s4_1_transfer_check.py`（AFFO-15 的指标，对齐方法不变，模型只用预训练实例建）。
""",
    ),
    (
        "code",
        r"""
rows = []
for r in N["instances"]:
    t = r.get("transfer") or {}
    rows.append([
        r["task"], r["instance"], r["demos"], r["drawn"] if r["page"] else "—",
        f"{t['landing']:.3f}" if t else "n/a", f"{t['axis_deg']:.1f}" if t else "n/a",
        ("PASS" if t.get("passed") else "FAIL: " + "+".join(t.get("missed", []))) if t else "n/a",
        f"{r['label']['contact_cm']:.1f} / {r['label']['closing_deg']:.0f}" if r.get("label") else "n/a",
        "画了" if r["page"] else "没画",
    ])
md_table(["task", "instance", "demos", "drawn demos", "landing", "axis median (deg)", "AFFO-15 line", "label-truth cm / deg", "page"], rows)
""",
    ),
    (
        "md",
        r"""
### 2.2 实例页

每页：类别框架里的地图（3D）→ 搬到该实例上的标签（两个视角，红 = 类别标签，绿 = 演示真值）→ 两个相机上的五层（得分、闭合线、接近方向、接触深度 cm、置信度），标签行在上、该演示真值行在下 → 前 4 个演示的叠加。页底是着陆率、闭合轴误差和形状参数（高度、长度、宽度、把手伸出量）。

抽屉平台的结论要和页面一起看：抽屉把手在 AFFO-15 的着陆率指标上不达标（被评的是人手抓取，不是把手上的任意位置，该指标和杆状把手不匹配；推断），页面上的 FAIL 是按线如实写出的。
""",
    ),
    (
        "code",
        r"""
for r in N["instances"]:
    if r["page"]:
        display(Markdown(f"**{r['task']} · {r['instance']}**"))
        show(M / r["page"], 1100)
""",
    ),
    (
        "md",
        r"""
### 2.3 S4-0 新形状上的迁移检验

新形状：高瘦、矮胖（杯子按各轴缩放）、长把手（`mug_8`）、把手型号 held-out、把手缩放（抽屉）。没有演示的形状，参考抓取用「把预训练演示按同样的缩放变换」得到（推断：缩放后的演示，不是真实演示）。每个单元用 leave-one-instance-out 的模型，不用目标划分调参。
""",
    ),
    (
        "code",
        r"""
v = N.get("transfer_s4_0_variants", {}).get("cells", {})
rows = []
for cell, rep in v.items():
    p = rep.get("pooled")
    fails = rep.get("failing", {})
    rows.append([cell, rep["method"][:60], f"{p['landing']:.3f}" if p else "per instance", f"{p['axis_deg']:.1f}" if p else "",
                 p["grasps"] if p else "", len(fails), ", ".join(f"{k}:{'+'.join(m)}" for k, m in list(fails.items())[:6])])
md_table(["cell", "method", "landing", "axis median", "grasps", "failing instances", "which items (first 6)"], rows)
""",
    ),
    (
        "md",
        r"""
## 3 · 测试时真值函数（环境状态 → 类别记录）

`category_truth_record(env, model, name)` 不读演示。下表是在真实预训练场景里、抓取事件那一步调用它，与演示的真实接触点和闭合线比较的结果。
""",
    ),
    (
        "code",
        r"""
t = N.get("truth_check", [])
md_table(["task", "episode", "instance", "source", "contact-demo cm", "closing-demo deg"],
         [[r["task"], r["episode"], r["instance"], r["source"], f"{r['contact_to_demo_cm']:.1f}", f"{r['closing_to_demo_deg']:.0f}"] for r in t])
""",
    ),
    (
        "md",
        r"""
## 4 · 类别级配对反事实

每个样本：从预训练演示出发，把演示里的动作按「以物体为中心的片段变换」（MimicGen 的做法，仓库内最小实现）搬到新的抓取位置，在模拟器里闭环执行，**只保留环境判定成功的**，并做一次确定性回放核对（状态偏差 0）。
类型：(b) 同一把手上的另一个可行抓取（杯子：环上另一个方位角 `azimuth_deg`，或沿把手移动 `shift_m`；抽屉：沿把手另一个位置 `slide_m`）；
(a) 同场景换同类另一个实例（第二轮）：把场景里的杯子 / 把手换成**预训练划分里**的另一个实例（只读用 S4-0 的 `_patch_style_loading` / 变体机制，不用目标划分、不用 S4-0 测试形状、不用 held-out 把手），抓取按两个实例的类别框架之间的变换搬过去，再做和 (b) 一样的物体中心片段变换、闭环执行、只留环境成功并通过回放的；每个样本记录用了哪个实例。第三轮重做了 (a)：场景文件沿用示范的，只换杯子 / 把手的 body；X 的标签和 Y 的标签用同一个函数读取；手保持示范里相对物体的运动（`counterfactual.swap_carry_demo`）。

### 4.1 生成成功率
""",
    ),
    (
        "code",
        r"""
show(M / "generation_table.jpg", 900)
S = N["summary"]
rows = []
for task, s in S.items():
    for k, d in s["by_variant"].items():
        rows.append([task, k, d["tried"], d["env_success"], d["kept"], f"{d['kept'] / d['tried']:.2f}" if d["tried"] else ""])
    rows.append([task, "**total**", s["tried"], s["env_success"], s["kept"], f"{s['success_rate']:.3f}" if s["success_rate"] is not None else ""])
    sw = s["swap"]
    for k, d in sw["by_variant"].items():
        rows.append([task, k + " (a)", d["tried"], d["env_success"], d["kept"], f"{d['kept'] / d['tried']:.3f}" if d["tried"] else ""])
    rows.append([task, "**total (a)**", sw["tried"], sw["env_success"], sw["kept"], f"{sw['success_rate']:.3f}" if sw["success_rate"] is not None else ""])
md_table(["task", "variant", "tried", "env success", "kept", "kept / tried"], rows)
rows = []
for t, s in S.items():
    for tag, d in (("(b) another grasp", s), ("(a) another instance", s["swap"]), ("(a)+(b)", s["all"])):
        rows.append([t, tag, d["source_demos"], d["variants_total"], d["skipped_outside_handle"], d["kept"], d["instruction_unchanged"], d["instruction_changed"], d["max_replay_state_dev"]])
md_table(["task", "type", "source demos", "variants (all)", "skipped", "kept", "kept: instruction unchanged", "kept: instruction changed", "max replay state dev"], rows)
display(Markdown("**(a) 用到的实例（尝试 / 保留）**"))
md_table(["task", "instance", "tried", "kept"], [[t, k, d["tried"], d["kept"]] for t, s in S.items() for k, d in s["swap"]["instances"].items()])
""",
    ),
    (
        "md",
        r"""
### 4.2 全部样本总表（标明哪些画了页）
""",
    ),
    (
        "code",
        r"""
table = N["selection"]["table"]
rows = [[sid, "kept" if v["kept"] else ("failed" if v["tried"] else "skipped"), "画了" if v["drawn"] else "没画"] for sid, v in table.items()]
display(Markdown(f"共 {len(rows)} 个变体，画了 {sum(1 for r in rows if r[2] == '画了')} 个。"))
md_table(["sample", "result", "page"], rows[:400])
""",
    ),
    (
        "md",
        r"""
### 4.3 配对页：原始 vs 反事实

每页：左右并排的原始演示与反事实（左相机，四个关键帧）；两张 `interaction_record/v1` 的逐字段对比（来源列：`category:*` / `demo`）；抓取器轨迹（灰 = 原始，橙 = 反事实）和夹爪开合；成功还是失败，以及复现命令。
""",
    ),
    (
        "code",
        r"""
for item in N["cf_pages"]:
    display(Markdown(f"**{item['cell']} · {item['sample']} · {'KEPT' if item['kept'] else 'FAILED'}**"))
    show(M / item["page"], 1100)
""",
    ),
    (
        "md",
        r"""
### 4.4 缩略图总表（全部保留样本）
""",
    ),
    ("code", r"""show(M / "thumbnails_kept.jpg", 1300)"""),
    (
        "md",
        r"""
## 5 · S4-0 场景上的几何数字（不读演示）和实例页（第二轮）

下表每格取前 4 个场景（按 `episode_seed(4000, task, i)` 的顺序），数字只由实例表面和场景里的标签算出（`affordance_vla/affordance/category_geom.py`），不读任何演示，也没有改对齐方法：

- **接触点到实例表面（cm）**：标签的接触点是吸附到表面上的点，所以按构造应为 0；另列抓取中心到表面的距离（抓取中心在把手的杆里，不在表面上）。
- **在把手部位：** 接触点距表面 ≤ 1.5 cm，且最近的表面点属于被抓的部位：杯子 = 把手（只用表面点拟合类别框架，x > 1.05 的点）；抽屉 = 把手实例本身。
- **闭合线与把手长轴夹角（度，0–90）：** 把手长轴 = 把手点的主轴；夹爪横跨一根杆时应为 90°。把手点前两个奇异值之比 < 1.5 时没有长轴（旋钮），夹角记为无定义（`null`，附原因）。
- **抽屉：标签运动方向与场景滑轨夹角（度）、打开方向符号：** 符号 = 关节从当前值起活动范围更大的一侧。
""",
    ),
    (
        "code",
        r"""
G = N.get("s40_scenes", [])
def axis_text(r):
    if r["closing_vs_handle_axis_deg_median"] is None:
        return f"undefined (no long axis: singular value ratio {r['handle_axis_ratio_min']:.2f})"
    lo, hi = r["closing_vs_handle_axis_deg_range"]
    return f"{r['closing_vs_handle_axis_deg_median']:.0f} ({lo:.0f}-{hi:.0f})"
rows = []
for r in G:
    rows.append([
        r["cell"], r["scenes"], f"{r['contact_to_surface_cm_max']:.2f}", f"{r['centre_to_surface_cm_max']:.2f}", r["on_part"],
        axis_text(r),
        f"{r['motion_vs_joint_deg_max']:.1f}" if "motion_vs_joint_deg_max" in r else "-", r.get("open_sign_ok", "-"),
    ])
md_table(["cell", "scenes", "contact->surface max (cm)", "grasp centre->surface max (cm)", "on the handle", "closing vs handle axis: median (range) deg", "motion vs slide joint max (deg)", "open sign ok"], rows)
for r in G:
    display(Markdown(f"**{r['cell']}**"))
    show(M / r["page"], 1100)
""",
    ),
]
