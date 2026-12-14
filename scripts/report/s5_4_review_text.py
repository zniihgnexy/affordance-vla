"""The words of the S5-4 review notebook, standard v1.1 (AFFO-73). Numbers come from summary.json, the bundle rows and the tracks."""

from __future__ import annotations

from collections import Counter

LEGEND = "颜色：真值绿；2D 头（K-Pred）红；路线 B（K-Pred-Reg）紫；给策略的计划（K-GT）蓝；C0 灰；执行的夹爪轨迹橙；仿真器补的字段黄底。"


def title(summary: dict, commit: str) -> str:
    n = {g: {c: v["n"] for c, v in cells.items()} for g, cells in summary["rates"].items()}
    return f"""# 阶段 5 · S5-4 新 map 头进闭环：K-Pred-Reg（AFFO-73）

按「affordance map 可视化审核标准 v1.1」（AFFO-49 评论 `01a265b3…`）做的页。**这份包不写主结论**：主结论等 R2 和审批 6。正文只讲一个 `M_tall_thin` 回合，四张大图：地图 → 记录 → 动作 → 结果；全量缩略页和其余精选页放在附录。

- **K-Pred-Reg**（新）：AFFO-66 的 K-GT 策略，不另训；计划来自路线 B（AFFO-71 的 B-geo：把类别 map 配准到两张深度图的杯子点云上，`pred:category_reg`）在回合开头读一次的记录。`kind`、`motion`、`turn` 和计划终点的规则同 K-Pred：由仿真器补，标黄底，不算地图的功劳。
- **对照**：C0、K-GT、K-Pred（2D 头）没有重跑，直接用 AFFO-66 的 `episodes.jsonl`，按种子配对。
- 测试格：`M_seen`、`M_tall_thin`，每格每组 60 个回合（种子同 AFFO-66），`clients=12`，同时只有一个闭环作业。每组每格回合数：{n}
- 路线 A（点云头）没过离线通过线，没进闭环。
- 提交：`{commit}`。
- {LEGEND}"""


def summary_md() -> str:
    return """## 1. 汇总页

成功率、归因、起点选点、保住的增益（两个头并排）、配对差。区间是预注册的配对 bootstrap（对种子重采样 10000 次，种子 20261210）；柱上的细线是 Wilson 区间，只用来画图。

**看哪里：** `K-Pred-Reg` 一列和 `K-GT`、`K-Pred` 比；`M_tall_thin` 上 K-GT 比 C0 只高 1.7 个点，所以「保住的增益」的分母很小，比值（3.0）没有统计意义，区间跨过 0。"""


def example_md(cell: str, index: int, selection: dict, seed: int) -> str:
    sel = selection[cell]
    return f"""## 2. 例子：`{cell}` · index {index}（种子 {seed}）

**选法（看结果前就定的规则，v1 §4）：** 每格最多 4 个 = 按种子顺序的前 2 个 + 组间结果不一致的回合（K-GT 成功而 C0 失败的优先）。规则是 `s5_1_stats.select_episodes`，由脚本完成。`{cell}` 这次选中 {sel["indices"]}。

**正文用哪个：** 我挑了选中里第一个「K-GT 成功、C0 失败」的回合（index {index}）。**这一步是看了结果之后挑的**：我已经知道这格的汇总数字，挑它是因为四组结果各不相同（C0 失败、K-GT 成功、K-Pred 记录选错、K-Pred-Reg 记录选对但失败），能把链条上每一环讲清楚。它不是随机抽样，不代表这格的典型情况；其余选中回合在附录 B。"""


FIG1 = """**看哪里：** 上排是路线 B 的「地图」：把类别 map 的得分搬到配准后的杯子点云上，只有把手区的点有分（颜色从紫到黄），杯身是 0（深紫）。左右两张是放大的杯子；右上是俯视图，杯身是圆，把手是圆外伸出的一条尾巴，紫星（选点）在尾巴根部，绿星（真接触点）紧挨着。下排是 2D 头（K-Pred）的稠密 map（上两行是预测，下两行是同一画面的真值）：得分散在咖啡机、台面、机械臂上，最亮的地方离杯子很远。"""

FIG2 = """**看哪里：** 上排 C：两个头各选了一个接触点，红星是 2D 头，紫星是路线 B，绿星是真接触点；右边两张放大，真接触点在杯把上，紫星压在它上面，红星在杯把外的空中。中间 D：接触点和方向（箭头 5 cm 长，实线是接近方向，虚线是闭合线），红色那组离绿色很远。下面 E：记录 → 计划里每个字段的值、对真值的误差、来源；黄底的字段是仿真器补的，不是地图读出来的。"""

FIG3 = """**看哪里：** 左上是四组夹爪轨迹叠在一个 3D 图里（点是第一次接触），右上是夹爪到真接触点的距离随时间的变化（竖虚线是每组的第一次接触），右中是夹爪开度，下排是 K-Pred-Reg 几次查询的动作块（橙色）。K-GT 和 K-Pred-Reg 的曲线前半程几乎重合：最近分别到 1.7 cm 和 2.2 cm（第 119、110 步），夹爪在第 117、109 步合上；之后 K-GT 在第 340 步重新张开，第 375 步成功，K-Pred-Reg 到第 562 步才张开，跑满 600 步失败。K-Pred 一直在 9.4 cm 以外，夹爪没合上；C0 最近 6.8 cm。表里的数字是从轨迹算出来的。"""

FIG4 = """**看哪里：** 每行一组，四列是接近、第一次接触、接触后 1 s、结束（左相机，橙色是夹爪走过的路径，绿星是真接触点）。K-GT 和 K-Pred-Reg 在前三列几乎一样；第四列 K-GT 在第 375 步成功结束，K-Pred-Reg 跑满 600 步失败。左边是结果和归因类别（类别按记录和后续动作分，AFFO-66 标准 §2G：记录偏了 3–10 cm 但回合成功的，也算 `record_wrong`）。"""


def video_md() -> str:
    return "**视频**（四列：K-GT、K-Pred、K-Pred-Reg、C0；绿点是真接触点，红点是 2D 头选的接触点）。"


def d_note_md(note: str) -> str:
    return f"""## 3. 真值接触点在不在把手上（VLA Lead 放行评论的一句话）

问题：`M_tall_thin` 上，路线 B 读的点和真值点绕杯身差约 50°，这时真值点还在不在把手上？

**{note}**

下图是这类回合中的 4 个（读点离真值 3–10 cm，绕杯身 41°–62°）：灰点是观察到的表面，绿点是路线 B 认为的把手区，圆是拟合的杯身。**看哪里：** 绿星（真值点）落在杯身圆上，离绿色的把手点有 2.5–3.2 cm；紫星（路线 B 的读点）在把手上。"""


def appendix_md() -> str:
    return "## 附录\n\n以下是全量和其余回合，正文没用到。"


def thumbs_md() -> str:
    return """### 附录 A：全量缩略页

每个回合一行，组并排（C0、K-GT、K-Pred、K-Pred-Reg），每组五帧（开始、接近、接触、碰后 1 s、结束，左相机），标题写结果和记录里的接触点离真值多少 cm。缩略帧上没有画选点（选点画在精选页的 C 面板上），这是对标准 §4 的偏离，和 AFFO-66 一样。"""


def pages_md(selection: dict, example: tuple[str, int]) -> str:
    lines = [
        f"- `{c}`：{s['indices']}（{', '.join(f'{i}: {r}' for i, r in s['reason'].items())}）"
        for c, s in selection.items()
    ]
    return (
        """### 附录 B：其余精选回合的结果图（同正文图 4：四组，接近、接触、碰后 1 s、结束）

选中的回合：

"""
        + "\n".join(lines)
        + f"\n\n正文的例子 `{example[0]}` · {example[1]} 不重复。每张图左边是结果、归因类别、记录里的接触点离真值多少 cm。"
    )


def frame_md(rows: list[dict]) -> str:
    bad = [r for r in rows if r["frame_match"] is False]
    if not bad:
        return "### 附录 C：全部回合的表\n\n**`frame_match` 不一致的回合：0 个**（K-GT、K-Pred、K-Pred-Reg 每个回合都比对了读 map 的画面和执行时的画面；C0 没有这个检查）。"
    ids = ", ".join(f"{r['group']}/{r['cell']}#{r['index']}" for r in bad)
    return f"### 附录 C：全部回合的表\n\n**`frame_match` 不一致的回合：{len(bad)} 个**（按组：{dict(Counter(r['group'] for r in bad))}），标红，结论不靠这些回合：{ids}。"


def selfcheck_md(items: list[tuple[bool, str]]) -> str:
    return "## 自检（标准 v1.1）\n\n" + "\n".join(f"- [{'x' if ok else ' '}] {text}" for ok, text in items)
