"""The words of the R0 review notebook (AFFO-65): Chinese explanations, English labels inside the figures. Every number is
passed in from the bundle by `build_r0_review.py`, so the text cannot disagree with the pictures.
"""

from __future__ import annotations


def title(n: dict, cons: dict | None, maps_drawn: bool) -> str:
    status = (
        "**map 热图面板（B 面板，以及视频里的 map 叠加）已画出，来自 GPU 重算（与保存的计划一致）。**"
        if maps_drawn
        else "**状态：map 热图面板（B 面板）和视频里的 map 叠加是空的，写明了原因。** 其余面板（A、C、D、E、F、G、视频）都用 S3-2 实际保存的解码结果和闭环记录，已画。"
    )
    why = ""
    if cons and not maps_drawn:
        c = cons["cpu_bf16_text_cache"]
        why = (
            f"\n\n**为什么 B 面板是空的（事实）：** 80 个回合开头的稠密 map 没有存下来，我在 CPU 上用同一条链路（冻结的 Qwen3-VL 特征 → `dense_s2.pt` → 解码）重算，每个回合 {c['seconds_per_episode']:.1f} 秒，可行；"
            f"但重算结果与 `plans/*.json` 对不上 1 mm：80 个回合里候选个数相同 {c['same_count']}、选中的候选相同 {c['same_chosen']}、"
            f"**选中点误差 ≤ 1 mm 只有 {c['chosen_within_1mm']}，全部候选都 ≤ 1 mm 的是 {c['all_within_1mm']}**（选中点误差中位数 {c['chosen_median_mm']:.2f} mm，90 分位 {c['chosen_p90_mm']:.1f} mm，最大 {c['chosen_max_mm']:.1f} mm）。"
            "按 issue 的规则，不一致就不画。（推断：CPU 和 GPU 上 bf16 的舍入不同，冻结特征有细微差别，传到解码里变成毫米级的位移，个别回合换了候选。）"
            "补上需要在 GPU 上重跑同一条链路一次（约 2 分钟，一张卡），脚本已写好但没有提交，等 VLA Lead 批准，见记录文档第 3 节。"
        )
    return f"""
# R0 可视化审核包：学出来的 map → 记录 → 计划 → FiLM 闭环

AFFO-65（AFFO-49 阶段 3 的 S3-V，只用 CPU）。这份包把 S3-2（AFFO-60）实际跑出来的 80 个回合——**从图像读出 map、解码成 `interaction_record`、变成 21 个数的计划、交给 FiLM F 4k 执行**——一步一步画出来，
让你能从图上直接看到错在哪，再判断最终输出是否符合预期。审核标准是 AFFO-49 评论「affordance map 可视化审核标准 v1」，这份包按它的第 1–5 节做，核对清单在最后（第 6 节）。

{status}{why}

**一句话的结果（S3-2 的数，本包重新算过，与 AFFO-60 的验收一致）：** 学出来的 map 给计划，成功 **{n["success_map"]}/{n["n"]}**；同种子给真值计划，成功 **{n["success_true"]}/{n["n"]}**。
选中的接触点离真值 ≤ 3 cm 的只有 **{n["hit"]}**，位置偏（3–10 cm）**{n["position_off"]}**，选错目标（> 10 cm）**{n["wrong_target"]}**。

**怎么读图。** 配色固定（三次审核都一样）：真值**绿**；地图或模型给的**红**；送进策略的计划**蓝**；实际夹爪轨迹**橙**；没被选中的候选**灰**；用真值补上的字段**黄底**。
3D 一律是机器人底座坐标系，距离 cm，角度度。图中标注是英文，说明是中文。
"""


def summary_md() -> str:
    return """
## 1. 汇总图

**流程总览**：一个成功回合（上）和一个「目标选错」回合（下），把 输入 → map → 解码 → 记录 → 计划 → 动作 → 结果 串起来。
两个回合不是看了结果挑的：是已画回合里，按（任务、种子序号）顺序，第一个成功的和第一个「目标选错」的，而且都有仿真状态。
"""


def numbers_md(n: dict) -> str:
    c = n["classes"]
    return f"""
**核对清单要用到的数（80 个回合，地图计划，F 4k）：**

| 数 | 值 | 对照 |
| --- | --- | --- |
| 读 map 的画面就是执行时的画面（`frame_match`） | {n["frame_match"]}/80 | S3-2：75/80，5 个不一致的回合在页眉标红，总表里单列 |
| 选中的接触点离真值 ≤ 3 cm（命中） | {n["hit"]}/80 | S3-2：选对接触点 14/80 |
| 位置偏（3–10 cm）/ 选错目标（> 10 cm） | {n["position_off"]} / {n["wrong_target"]} | S3-2：37 / 29 |
| 「记录错」的 {n["wrong_n"]} 个回合里，对的位置出现在候选里 | {n["wrong_right_place_listed"]}/{n["wrong_n"]} | — |
| 闭合轴离真值 ≤ 20° | {n["closing_ok"]}/80（其中接触点也命中的 {n["closing_ok_among_hit"]}） | AFFO-15 的线：闭合轴 ≤ 20° |
| 进场方向离真值 ≤ 20° | {n["approach_ok"]}/80 | 见下面第 5 项的说明：两边的定义不同 |
| 第一次交互事件在给定接触点 5 cm 内 | {n["followed_5cm"]}/80 | S3-2：31/80 |
| 成功 / 只有地图计划成功 / 只有真值计划成功 | {n["success_map"]} / {n["only_map"]} / {n["only_true"]} | S3-2：17 / 1 / 24 |
| 失败归因（记录错 / 记录对没跟上 / 跟上了没成功 / 成功） | {c["map_wrong"]} / {c["not_followed"]} / {c["followed_failed"]} / {c["success"]} | S3-2：66 / 3 / 3 / 8；「其他」：{n["other"]} |
"""


def selection_md(rule: dict) -> str:
    return f"""
## 2. 选回合的规则和 80 个回合的总表

**规则在看结果之前就定了，代码就是下面这段（`affordance_vla/viz/r0_select.py`），回合是脚本选的，不是手选的：**
- **A 类：** 每个任务按种子顺序（`index` 0–{rule["A_indices"] - 1}）取前 {rule["A_indices"]} 个，共 8×{rule["A_indices"]} = {8 * rule["A_indices"]} 个。`index` 0–{rule["states_indices"] - 1} 有仿真状态，画完整条带和视频；`index` {rule["A_indices"] - 1} 只画静态条带。
- **B 类：** 地图计划和真值计划结果不一致的回合全部画（只有地图计划成功 1 个，只有真值计划成功 24 个），每个任务最多 {rule["B_cap_per_task"]} 个，按种子顺序；和 A 类重复的记为 `A+B`，不另画。
- 其余回合只在总表和全量缩略页里（第 3 节），所以每个回合都能扫一遍。
"""


def consistency_md(stats: dict[str, dict]) -> str:
    rows = "\n".join(
        f"| {name} | {s['n']} | {s['same_count']} | {s['same_chosen']} | {s['chosen_within_1mm']} | {s['all_within_1mm']} | "
        f"{s['chosen_median_mm']:.2f} / {s['chosen_p90_mm']:.1f} / {s['chosen_max_mm']:.1f} | {s['seconds_per_episode']:.1f} |"
        for name, s in stats.items()
    )
    return f"""
### 补 map 的一致性检查（CPU）

做法：`scripts/affordance/r0_recompute_maps.py`，把 `frames/*.npz` 的两路画面走同一条链路（`OnlineMap`：冻结 Qwen3-VL-4B 特征 → `dense_s2.pt` → `decode_head_frame` → 指令选目标），
设备 CPU、dtype bf16（和 GPU 那次相同），再与 `plans/*.json` 的候选和选中的接触点逐点比。两种指令向量：`cache` 是 S2-1 缓存里已有的标准化向量（GPU 当时算的，
80 个回合的 38 条指令里 34 条在缓存里），不在缓存里的用 CPU 模型；`model` 全部用 CPU 模型。判据：候选个数相同、选中的候选相同、点误差 ≤ 1 mm。

| 指令向量 | 回合 | 候选个数相同 | 选中候选相同 | 选中点 ≤ 1 mm | 全部候选 ≤ 1 mm 且选中相同 | 选中点误差 中位 / 90 分位 / 最大 (mm) | 每回合秒 |
| --- | --- | --- | --- | --- | --- | --- | --- |
{rows}

**结论（事实）：** CPU 能算（每回合约 3 秒），但与 GPU 那次不一致，不满足 ≤ 1 mm，所以 B 面板按规则空着。差别很小的回合居多，但有换了候选的回合，不能当作同一个 map。
"""


def thumbs_md() -> str:
    return """
## 3. 全量缩略页：80 个回合各占一行

每个回合一行：左视角上的解码候选（灰）、选中的（红星）、真接触点（绿星）；夹爪轨迹（橙，虚线是同种子真值计划那一次）；有仿真状态的回合有 4 个关键帧（接近、接触、碰后 1 s、结束）；右边是结果、归因和选中点的误差。
**没有仿真状态的回合（`index` ≥ 3，56 个）关键帧写「no states」。** 它们的轨迹来自 `trace`（每 8 步一次夹爪位置，相对底座），按「底座没动」处理，是近似的。
对照（事实）：重放了状态的 24 个回合（地图计划和真值计划共 48 次运行）里，底座在整个回合里最多移动 9.5 cm，中位数 0.9 cm，87% 在 5 cm 以内。没有状态的回合的误差量级（推断）与此相近，不影响 3 cm / 5 cm / 10 cm 的粗判断，但接近 3–5 cm 线的曲线不要当精确值读。
"""


def pages_md(n_pages: int) -> str:
    return f"""
## 4. 精选回合：每个回合一页（A–G 七个面板）和一段视频

共 {n_pages} 个回合（规则见第 2 节）。每页的页眉给出回合 id、任务、种子、组、结果；`frame_match` 不一致的回合页眉标红「FRAME MISMATCH」。
面板：**A** 输入；**B** map（预测在上、真值在下，两路画面，5 列）；**C** 解码；**D** 3D 视图（正面、俯视）；**E** 记录和计划的表；**F** 动作（轨迹、距离曲线、夹爪开合）；**G** 结果、归因和关键帧。
缺的面板写「no data: 原因」。视频左边是地图计划、右边是同种子的真值计划，叠加：计划接触点（蓝）、真接触点（绿）、夹爪轨迹（橙）。
"""


def checklist_md(n: dict, b) -> str:
    """The member's checklist (issue section 5; review standard section 6), each item with what the figures show. Items that
    depend on the dense map (panel B) say so: they cannot be ticked from this package."""
    c = n["classes"]
    maps_drawn = any((b.root / "episodes" / r["id"] / "maps.npz").exists() for r in b.table)
    item1 = (
        "**看图的位置：** 每页的 B 面板。"
        if maps_drawn
        else "**这一项这份包回答不了（没有 map 热图）：** B 面板和视频里的 map 叠加是空的（原因见开头和记录第 3 节），所以看不到高分区落在哪。能说的只有间接证据：解码出来的候选（C 面板、缩略页里的灰点）落在哪里、选中的点离真值多远——见第 2 项。"
    )
    return f"""
## 5. 核对清单（逐项打勾；每项后面是图上看到了什么）

- [ ] **高分区是不是落在该落的部位上（把手、杯把、旋钮）。** {item1}
- [ ] **解码选的目标对不对；选错时，对的目标有没有出现在候选里。** 误差分布图（第 1 节第二张）：80 个回合里选中点离真值 ≤ 3 cm 的 **{n["hit"]}** 个，3–10 cm 的 **{n["position_off"]}** 个，> 10 cm（选错目标）的 **{n["wrong_target"]}** 个。
  在「记录错」的 {n["wrong_n"]} 个回合里，对的位置出现在候选列表里的有 **{n["wrong_right_place_listed"]}** 个（C 面板灰点；缩略页）——即多数「记录错」的回合，对的位置**根本不在候选里**，不是选择规则挑错了（事实：候选 ≤ 3 cm 才算「出现」）。原因在更前面，热图或解码没有在对的位置出候选；热图本身这份包没画出来（推断）。
- [ ] **动作是不是朝计划点走。** F 面板的距离曲线（橙）和每页的 3 / 5 cm 线：第一次交互事件落在给定接触点 5 cm 内的有 **{n["followed_5cm"]}/80**。
  「记录对但动作没跟上」{c["not_followed"]} 个、「跟上了但没成功」{c["followed_failed"]} 个（归因图，第 1 节第三张；每页 G 面板写判据数字）。有仿真状态的回合（`index` 0–2）看视频和关键帧；其余回合只有每 8 步一次的轨迹，是近似的。
- [ ] **失败原因从图上能不能看出来。** 归因图：80 个回合里「记录错」**{c["map_wrong"]}**、「记录对没跟上」{c["not_followed"]}、「跟上了没成功」{c["followed_failed"]}、成功 {c["success"]}。
  「记录错」的在 D 面板（3D）能看到红点离绿点有多远，在流程总览下半部（CoffeeSetupMug）能看到：夹爪离给定的（错的）点始终 36 cm 以上，离真接触点最近 18 cm，两条曲线都没有降到 3 cm 以下——即这个回合里夹爪既没有走到错的点，也没有走到对的点（事实；为什么没有走过去，图上看不出来）。「跟上了没成功」的这 {c["followed_failed"]} 个，图上能看到夹爪走到了点附近，但看不出为什么没成功（夹爪朝向、抓取力度等没有画）——这是这份包的盲区。
- [ ] **记录和计划的字段、单位、坐标系是否清楚。** E 面板的两张表：每个字段列出预测、真值、误差、单位、坐标系、来源（`map` 解码 / `simulator`），模拟器补的 9 个数（motion、turn、kind）黄底。
  坐标系：记录在 `s2_1_scene`（渲染时的底座位姿，相机固定其上），计划在 `rc365_base`（策略的底座系，z 比 `s2_1_scene` 高 0.7 m，随机器人移动），图里统一换成底座系、单位 cm / 度。

**其它要用到的数（审核标准第 6 节）见本页上面「核对清单要用到的数」那张表。** `frame_match` 不一致的 {80 - n["frame_match"]} 个回合在页眉标红，总表 `frame match` 一列。
"""
