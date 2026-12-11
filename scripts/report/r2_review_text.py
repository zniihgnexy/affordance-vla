"""The words of the R2 review pack notebook (AFFO-66). Numbers come from summary.json and the bundle rows; nothing is typed in by hand."""

from __future__ import annotations

from collections import Counter


def title(summary: dict, bundle_commit: str) -> str:
    rates = summary["rates"]
    n = {g: {c: rates[g][c]["n"] for c in rates[g]} for g in rates}
    return f"""# 阶段 5 · S5-1 类别泛化主实验：R2 审核包（AFFO-66）

按「affordance map 可视化审核标准 v1」（AFFO-49 评论 `01a25b9e…`）做的 R2 审核包。**这份包不写主结论**：R2 由项目负责人先审，通过后才能写。

- 四组：**C0** 没有计划；**I-GT** 沿用 S2-2 的 F 4k（计划 = 类别 map 搬到测试实例上，逐示范训练）；**K-GT** 类别标签（M 和 D）加 S4-1 反事实 a、b 型；**K-Pred** 用 K-GT 的策略，计划来自在类别标签上重训的地图头。四组都是 FiLM 路线 F、8 个任务、12000 步计划里的 4000 步。
- 测试格：`M_seen`、`M_tall_thin`（四组各 60 个回合）、`D_seen`（只有 C0 和 K-GT，辅助）。同种子（基础种子 4000），所以四组看到同一个厨房、同一个物体。
- 每组每格回合数：{n}
- 运动方向、转向、类别（kind）由仿真器给出，标黄底，**不算地图的功劳**。
- 数据包提交：`{bundle_commit}`。
- 画面里颜色：真值绿，地图/模型红，给策略的计划蓝，实际执行的轨迹橙，没选中的候选灰，仿真器补的字段黄底。"""


def summary_md() -> str:
    return """## 1. 汇总页

条件 × 组的成功率（虚线是 S4-0 底座的数，引用，没有重跑）、归因分布、接触点和方向误差、三条通过线。区间是预注册的配对 bootstrap（10000 次重采样，种子 20261210）；图上的竖线只是 Wilson 区间，**只用来画图**。"""


def selection_md(selection: dict) -> str:
    lines = [
        f"- `{c}`：{s['indices']}（{', '.join(f'{i}: {r}' for i, r in s['reason'].items())}）；有成功：{s.get('has_success')}，有失败：{s.get('has_failure')}"
        for c, s in selection.items()
    ]
    return """## 2. 选回合的规则（看结果前就定好）

- **全量缩略页**：所有回合各占一行，不挑。
- **精选全页**：每格最多 4 个 = 按种子（索引）顺序的前 2 个 + 组间结果不一致的回合（K-GT 成功而 C0 失败的优先）。规则在 `affordance_vla/analysis/s5_1_stats.py::select_episodes`，在第一次评测之前提交（预注册），选择由脚本完成。

这次选中的：

""" + "\n".join(lines)


def frame_md(rows: list[dict]) -> str:
    bad = [r for r in rows if r["frame_match"] is False]
    unknown = [r for r in rows if r["frame_match"] is None]
    cnt = Counter(r["group"] for r in bad)
    if not bad:
        return f"**`frame_match` 不一致的回合：0 个**（K-Pred 每个回合都比对了读 map 的画面和执行时的画面；没有记录的 {len(unknown)} 个是没有这个检查的组）。"
    ids = ", ".join(f"{r['group']}/{r['cell']}#{r['index']}" for r in bad)
    return f"**`frame_match` 不一致的回合：{len(bad)} 个**（按组：{dict(cnt)}），页面上标红，结论不靠这些回合：{ids}。"


def thumbs_md() -> str:
    return """## 3. 全量缩略页

每个回合一行，组并排，每组五帧（开始、接近、接触、碰后 1 s、结束，左相机），标题写结果和记录里的接触点离真值多少 cm。**缩略帧上没有画 K-Pred 的选点**（选点画在精选全页的 C 面板上）；这是对标准 §4「C 的选点」的偏离。"""


def pages_md() -> str:
    return """## 4. 精选全页（A–G 七个面板 + 视频）

每页四列 = 四组。顺序：页眉、A 输入、（每组）B 地图、C 解码、D 三维方向、E 记录→计划表、F 动作块与距离曲线、G 结果和四个关键帧。C0 的 B–E 写「无计划」，I-GT 和 K-GT 不读学出来的地图，B、C 写明；缺的面板写「no data：原因」。"""


def checklist_md(summary: dict, rows: list[dict]) -> str:
    p = summary["pass_lines"]
    l1, l2, l3 = p["line1_k_gt_minus_c0"], p["line2_k_gt_minus_i_gt"], p["line3_retained_main"]
    pick = summary["k_pred_pick"]
    hits = {c: v.get("hit", 0) for c, v in pick.items()}
    return f"""## 5. 最终核对清单（标准 v1 §6，R2 用 1–6、10–14）

下面每一项写了**看哪里**和**这次的数字**；「符合预期」由你打勾。

| # | 核对项 | 看哪里 | 这次的数字 |
|---|---|---|---|
| 1 | 输入一致 | 页眉、`frame_match` 单列 | 见上一节 |
| 2 | 高分区落在对的部位 | K-Pred 的 B 面板 | 见 K-Pred 页 |
| 3 | 选对目标 | K-Pred 的 C 面板 | 选点分类（hit / position off / wrong target / nothing decoded）：{ {c: {k: v[k] for k in ("hit", "position off", "wrong target", "nothing decoded")} for c, v in pick.items() if v["n"]} } |
| 4 | 接触点准 | C、D | K-Pred 3 cm 内命中：{hits}；S3-2 参照 14/80 |
| 5 | 方向对 | D、E | 汇总页的误差表（接近方向、闭合轴，≤ 20° 的占比在 `summary.json`） |
| 6 | 记录可读 | E | 真值补的字段标黄底 |
| 10 | 动作朝计划走 | F | 汇总页的「第一次事件 5 cm 内」 |
| 11 | 碰到之后的动作对 | F、G 关键帧 | 看精选页 |
| 12 | 失败能归因 | G、汇总页 | 归因分布；「其他」单列 |
| 13 | 组间差别来自计划 | 精选页，K-GT 成功而 C0 失败的回合 | 通过线 1：{l1.get("difference")} 点，区间 {l1.get("ci95")}；通过线 2：{l2.get("difference")} 点，区间 {l2.get("ci95")}；通过线 3：{l3.get("retained")} |
| 14 | **整体输出符合预期** | 从 A 看到 G | 你来判断；不符合请写明卡在哪一环 |

**审核结论（三选一，写在审核 issue 上）**：通过 / 有条件通过 / 不通过。"""


def selfcheck_md(items: list[tuple[bool, str]]) -> str:
    lines = [f"- [{'x' if ok else ' '}] {text}" for ok, text in items]
    return "## 6. 交付自检（标准 v1 §5）\n\n" + "\n".join(lines)
