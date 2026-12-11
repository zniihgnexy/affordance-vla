"""Section 1 of the review of 7 - 13 Dec 2026: the affordance map and the closed loop in interactive 3D.

Imported by `build_weekly_2026_12_07.py`, whose set-up cell (`weekly_2026_12_07_media.SETUP`) provides `ROOT`, `Image`, `V`
(`viz3d_review`), `R0`, `R2` and `S52`. The 3D figures are drawn from the tracked R0 and R2 bundles; the images are the R0 summary
figures and the S5-2 pages. Figure annotations are English, the text is Chinese.
"""

R0_SUMMARY = "report/media/2026-12-09_affordance_R0_review/summary"

R0_EXAMPLES = (
    (
        "OpenDrawer_1411767989",
        "R0 · OpenDrawer · hit (1.8 cm)",
        "**例 1：抽屉，命中**（OpenDrawer，选中点离真值 1.8 cm）。高分格聚在把手上，选中点和真值几乎重合。",
    ),
    (
        "CoffeeSetupMug_853650568",
        "R0 · CoffeeSetupMug · position off (9.9 cm)",
        "**例 2：杯子，位置偏**（CoffeeSetupMug，9.9 cm）。高分区落在杯子附近，但是一大片，选中点偏到了杯身的另一侧。",
    ),
    (
        "CoffeeSetupMug_1172741150",
        "R0 · CoffeeSetupMug · wrong target (65 cm)",
        "**例 3：杯子，选错目标**（CoffeeSetupMug，65 cm）。高分区落在台面和别的物体上，候选里根本没有杯把手。"
        "这就是 R0 里大多数失败的样子，也是开路线 A、B 的原因。",
    ),
)

R2_EXAMPLES = (
    ("M_tall_thin_011", "R2 · M_tall_thin #11 (K-GT success, C0 fail)"),
    ("M_tall_thin_000", "R2 · M_tall_thin #0 (first by seed order)"),
)


def _map_cells(md, code) -> None:
    md(r"""
## 1 · 交互式 3D：map 在 3D 里是什么样，手往哪里走

### 1.1 `typical.png` 里 16 × 16 的"格子"，放回 3D

`typical.png` 只画了分数这一层，看上去像一张 2D 格子图（下面先放原图）。但每个格子还带着 3D 层：接触深度 `cdepth`、格内偏移、3D 闭合线、3D 接近方向。

下面三张交互图做了这几件事：
- 用两路相机的深度把场景重建成彩色点云；
- 把分数 > 0.3 的格子按"格子位置 + 偏移 + 头预测的接触深度"抬到 3D，用红色深浅表示分数；
- 叠上解码出的候选（灰圈）、最后选中的接触点（红叉）、真接触点（绿菱形）。

**读图提示：**
- 坐标系是策略的 base 系：x 向前，y 向左，z 向上，单位米。
- 解码时会在峰值附近按分数加权、再合并两路视角，所以候选点不一定正好落在某一个格子上。差 2–4 cm 是正常的。
""")
    code(f'Image(filename=str(ROOT / "{R0_SUMMARY}/typical.png"), width=1100)')
    for episode, title, text in R0_EXAMPLES:
        md(text)
        code(f'V.r0_map_figure(R0 / "{episode}", "{title}").show()')
    md("R0 的整条链路图：输入 → map → 解码 → 记录 → 计划 → 动作 → 结果。")
    code(f'Image(filename=str(ROOT / "{R0_SUMMARY}/flow.png"), width=1250)')


def _loop_cells(md, code) -> None:
    md(r"""
### 1.2 闭环：同一个种子下，四组的手往哪里走（S5-1，R2 包）

- **左图：** 四组（C0 无计划、I-GT、K-GT、K-Pred）末端执行器在世界坐标系里的路径。黑边圆点是第一次合爪的位置。绿菱形是真接触点（类别真值记录），红叉是 K-Pred 的 map 选出的接触点。
- **右图：** 手到真接触点的距离随步数的变化，虚线是 5 cm。
- 两个回合都是瘦高杯：第 11 号是 K-GT 成功、C0 失败的配对之一；第 0 号是按顺序抽的第一个回合。
- 真接触点是开局时杯子上的点。手抓起杯子以后，杯子跟着手走，所以右图后半段距离会变大。只看第一次接触之前的那一段就行。

图例里可以点掉某一组；鼠标滚轮缩放，拖动旋转。
""")
    for episode, title in R2_EXAMPLES:
        code(f'V.r2_figure(R2 / "{episode}", "{title}").show()')
    md("四组在三格上的成功数（R2 包的 `summary.json`，每格 60 个回合）：")
    code("""
import pandas as pd
pd.DataFrame(V.r2_summary_rows(R2.parent)).set_index("group")
""")


def _route_b_cells(md, code) -> None:
    md(r"""
### 1.3 路线 B：配准以后，类别 map 贴回到杯子上（S5-2）

路线 B 不再逐格猜 affordance。它的做法是：
1. 从两张深度图里找到杯子；
2. 拟合杯身和把手方向；
3. 把 S4-1 的类别 3D map 贴上去。

审核包只存了渲染好的页面，没有存 3D 数据，所以这里放静态页。每页的 D 面板就是 3D 视图。

下面先放汇总页，再放失败页 `M_tall_thin_002`：读数偏了 4.8 cm。
""")
    code('Image(filename=str(S52 / "summary.jpg"), width=1250)')
    code('Image(filename=str(S52 / "episode_M_tall_thin_002.jpg"), width=1250)')
    md(r"""
**怎么读这页**（AFFO-71 验收的几何分析，事实）：
- 杯身和把手方向都配准对了：杯身中心偏差 ≤ 1.5 cm，把手方向偏差 ≤ 25°。
- 但读出的点在把手正中，真值点却绕杯身偏开了 52°。闭合线差 66°。
- 两格合计 35 个没命中的帧里，32 个都是这种"配准对了、读数偏 3–6 cm"：
  - 见过的杯子：读低了约 4.3 cm；
  - 瘦高杯：绕杯身偏约 50°。
- **待查：** 瘦高杯上偏开 50° 的真值点还在不在把手上。这关系到基准真值，也关系到 S5-1 瘦高格的 I-GT / K-GT 计划，因为两者用的是同一个真值函数。
""")


def interactive_3d_cells(md, code) -> None:
    _map_cells(md, code)
    _loop_cells(md, code)
    _route_b_cells(md, code)
