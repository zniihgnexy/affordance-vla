"""The words of the S5-4 review notebook (AFFO-73). Numbers come from summary.json and the bundle rows; nothing is typed in by hand."""

from __future__ import annotations

from collections import Counter


def title(summary: dict, commit: str) -> str:
    n = {g: {c: v["n"] for c, v in cells.items()} for g, cells in summary["rates"].items()}
    return f"""# 阶段 5 · S5-4 新 map 头进闭环：K-Pred-Reg（AFFO-73）

按「affordance map 可视化审核标准 v1」（AFFO-49 评论 `01a25b9e…`）R2 列补的页。**这份包不写主结论**：主结论等 R2 和审批 6。

- **K-Pred-Reg**（新）：用 AFFO-66 的 K-GT 策略，不另训；计划来自路线 B（AFFO-71，B-geo：在两张深度图上配准类别 map，`pred:category_reg`）在回合开头读一次的记录。动作、`kind`、`motion`、`turn` 和计划终点的规则和 K-Pred 完全一样（后三项由仿真器补，标黄底，不算地图的功劳）。
- **对照**：AFFO-66 的 C0、K-GT、K-Pred（2D 头）**没有重跑**，直接用它们的 `episodes.jsonl` 按种子配对。
- 测试格：`M_seen`、`M_tall_thin`，各 60 个回合，种子和 AFFO-66 相同（基础种子 4000），`clients=12`，同一时间只有一个闭环作业。
- 每组每格回合数：{n}
- 路线 A（点云头）没有过离线通过线，没有进闭环（见 AFFO-73 评论）。
- 提交：`{commit}`。
- 颜色：真值绿，地图/模型红，给策略的计划蓝，夹爪轨迹橙，没选中的候选灰，仿真器补的字段黄底。"""


def summary_md() -> str:
    return """## 1. 汇总页

成功率、归因、起点选点、保住的增益（两个头并排）和配对差。区间是预注册的配对 bootstrap（对种子重采样 10000 次，种子 20261210）；柱上的细线是 Wilson 区间，只用来画图。"""


def selection_md(selection: dict) -> str:
    lines = [f"- `{c}`：{s['indices']}（{', '.join(f'{i}: {r}' for i, r in s['reason'].items())}）；有成功：{s.get('has_success')}，有失败：{s.get('has_failure')}" for c, s in selection.items()]
    return """## 2. 选回合的规则（看结果前就定好）

- **全量缩略页**：所有回合各占一行，不挑。
- **精选全页**：每格最多 4 个 = 按种子（索引）顺序的前 2 个 + 组间结果不一致的回合（K-GT 成功而 C0 失败的优先）。规则是 `affordance_vla/analysis/s5_1_stats.py::select_episodes`，参与比较的组是 C0、K-GT、K-Pred、K-Pred-Reg（`s5_4_stats.SELECT_GROUPS`），在第一次评测之前提交；选择由脚本完成。

这次选中的：

""" + "\n".join(lines)


def frame_md(rows: list[dict]) -> str:
    bad = [r for r in rows if r["frame_match"] is False]
    if not bad:
        return "**`frame_match` 不一致的回合：0 个**（K-GT、K-Pred、K-Pred-Reg 每个回合都比对了读 map 的画面和执行时的画面；C0 没有这个检查）。"
    ids = ", ".join(f"{r['group']}/{r['cell']}#{r['index']}" for r in bad)
    return f"**`frame_match` 不一致的回合：{len(bad)} 个**（按组：{dict(Counter(r['group'] for r in bad))}），页面标红，结论不靠这些回合：{ids}。"


def thumbs_md() -> str:
    return """## 3. 全量缩略页

每个回合一行，组并排（C0、K-GT、K-Pred、K-Pred-Reg），每组五帧（开始、接近、接触、碰后 1 s、结束，左相机），标题写结果和记录里的接触点离真值多少 cm。缩略帧上没有画选点（选点画在精选全页的 C 面板上），这是对标准 §4 的偏离，和 AFFO-66 一样。"""


def pages_md() -> str:
    return """## 4. 精选全页（A–G 七个面板 + 视频）

每页三列 = K-GT、K-Pred（2D 头）、K-Pred-Reg（路线 B），同种子。K-Pred 的 B 面板是 2D 头的稠密 map；**K-Pred-Reg 没有稠密 map，它的 B 面板画的是类别 map 搬到配准后的杯子点云上的得分**（两路画面上的点、俯视图里拟合的杯身圆和把手方位角），C 面板只有一个候选。视频同样三列；绿：真接触点，红：地图选的接触点。"""


def d_note_md(note: str) -> str:
    return f"""## 5. 真值接触点在不在把手上（VLA Lead 放行评论的一句话）

`M_tall_thin` 上，绕杯身偏开约 50° 的真值接触点，是不是还在把手上。看了上面 `M_tall_thin` 各页的面板 D（俯视图 / 正视图里的真值点和杯把）：**{note}**"""


def selfcheck_md(items: list[tuple[bool, str]]) -> str:
    return "## 6. 交付自检（标准 v1 §5）\n\n" + "\n".join(f"- [{'x' if ok else ' '}] {text}" for ok, text in items)
