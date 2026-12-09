# 闭环长条拉手抽屉：交互记录与交互球扫行程（AFFO-45，2026-12-07）

AFFO-43 的第 1 段。只用 CPU，只做仿真真值（来源 `oracle`）。目的：把"部件 + 两个候选抓位 + 运动 + 可行性 + 选中抓位"写成一个可存取的记录，
并用夹爪代理（手 + 手指，没有手臂）沿抽屉全行程扫一遍，给 demo 选场景。命令见 `EXPERIMENTS.md` §18，输出在
`$W/runs/rc365_ring_drawer/sweep_v1/`（`$W=/mnt/nas/xinyizheng/affordance_vla`）。

事实和推断分开：下面"结果"里的数字都是跑出来的；标"推断"的是我对原因的判断，没有单独验证。

## 1. 分支和合并检查

- 分支 `agent/vla-engineer/affo-45`，从 `origin/main` 起，并入 `origin/agent/vla-engineer/affo-20`（06c6b55）。合并 commit `2008677`。
- 冲突：`EXPERIMENTS.md` 只是节号（affo-20 的一节改为 §17，双方内容都保留）；`scripts/data/rc365_extract.py` 两边的改动逐行合并，affo-20 加的 `joint_suffix`
  并进 `rc365_label_episode.py`。
- oracle 计划输出合并前后逐字节相同：`scripts/rc365/dump_oracle_plan.py` 对 3 个 OpenDrawer 示范（事件步 129、152、139）各写计划向量和
  oracle 选的 body、joint，`origin/main` 与合并后各跑一次，`picked.json`、`plan_0000/0001/0002.npy` 四个文件 `cmp` 全部相同。

## 2. 记录的结构

代码 `affordance_vla/memory/record.py`，模式名 `interaction_record/v1`，JSON 往返无损（`tests/rc365/test_ring_record.py`）。

| 字段 | 内容 |
|---|---|
| `part` | `id`（把手 body 名）、`role`、`parent_frame`、`model`（把手资产名，如 CabinetHandle027）、`source`（`oracle`）、`confidence` |
| `grasps[]` | 每个抓位：`id`、`kind`、`point`、`approach`、`closing`（无向，规范化）、`width`、`hold_width`、`target_pose`（部件系）、`contact_patch` |
| `motion` | `joint_type`（slide）、`joint`、`axis`、`point`、`open_sign`、`q`、`q_target`（q\*）、`q_range`、`success_threshold`、`target_progress`；行程 `travel` 单位米 |
| `feasibility[]` | 每个抓位：`min_clearance`、`min_at_progress`、`min_part`、`min_blocker`、`feasible`（可行区间）、`complete`（全行程可行）、`first_blocked`、`clearance_open_q0`、`static`（只对不随抽屉动的几何）、`curve` |
| `selected`、`version`、`schema`、`meta` | g\*（`with_selected` 会把 `version` 加 1）、来源场景 |

所有向量在部件系（把手 body 系）。一个完整例子：`$W/runs/rc365_ring_drawer/sweep_v1/scenes/ep0043.json` 的 `record`（也可 `ring_record.py --episode 43` 重新生成）。

## 3. 候选抓位（`configs/rc365_ring_drawer/candidates.yaml`）

把手自己的轴：`out` 开抽屉的方向，`bar` 沿横杆，`wid` 在面板平面内垂直于横杆。抓位坐标原点是两指尖中点；闭合线按直线算，转 180° 是同一个抓位。

| 候选 | 含义 | 闭合线 | 接近方向 |
|---|---|---|---|
| `g1` | 横杆正中，从前面捏 | `wid` | `-out`（指尖朝面板） |
| `g2_post_pos`、`g2_post_neg`（g2 的变体 A） | 同样的捏法，挪到横杆两端靠近立柱处，两个端各一个，分开报 | `wid` | `-out` |
| `g2_over`（g2 的变体 B） | 从上往下，一指穿过横杆与面板之间的环 | `out` | `wid`，向下 |

数值：手指比横杆每侧多张开 2 cm（`open_margin_m`）；`post_*` 离立柱内侧 2.5 cm（`post_margin_m`）；指垫偏移 1.5 cm。写进记录的 g2 是 `g2_post_pos`
（`configs/rc365_ring_drawer/sweep_v1.yaml` 的 `record:`），g\* 默认 `g1`。

把手形状由 `ring_handle.py` 从碰撞几何按 1 mm 体素分析：横杆与面板之间有窗口（≥3 cm 宽、离面板平面自由深度 ≥5 mm、被两根立柱夹住）算"环"（loop）；
长度 <6 cm 算旋钮；其余（实心、背板、中间一根柱）算 `solid_backing`。

## 4. 交互球扫行程

- **夹爪代理**：夹爪的手 + 两根手指的碰撞几何，没有手臂、没有腕以上的东西。把 `geom_xpos / geom_xmat` 改到抓位对应的姿态再算距离；手指张开宽度 = 横杆（或候选）宽度 + 两侧 2 cm。
- **姿态随行程走**：T\_B\_E(q) = T\_B\_P(q) · T\_P\_E，把手随抽屉滑动，抓位相对把手不变。
- **余量**：`mj_geomDistance`，对 finger1、finger2、palm 各取到所有"非目标固体几何"的最小距离（排除机器人、自由关节物体、把手所在子树），距离上限 10 cm（`cap_m`）。
  `static` 版本再排除随抽屉关节一起动的几何（抽屉自己的面板、抽屉体），回答"固定的柜体、台面会不会挡"。
- **q\***：RoboCasa 抽屉的成功判据是 `Drawer.get_door_state() ≥ 0.95`（`kitchen_drawer.py::_check_success`；`get_door_state = -q / (0.55 × 抽屉深度)`，不是关节范围）。
  q\* 取开度 0.97 = 成功线 + 0.02 余量（`target_progress`）。`q_for_progress` 直接调 RoboCasa 自己的 `get_door_state` 反解 q，并核对线性和关节范围。
  102 个场景里 `door_state_at_q_target` 全是 0.97，`door_state_success_q` 全是 0.95。q\* 在 −0.32 到 −0.43 m（中位数 −0.32 m）。
- **可行**：每一步最小余量 >0（`threshold_m`，配置里可改）；步长 1 cm（`step_m`）；可行区间在步间线性插值。
- **单元测试**：`tests/rc365/test_ring_sweep.py` 用人工场景（墙与手相距已知 0.29 m 等）核对余量、移动面板、自由物体被排除、静态版本、区间。

**局限（要说清）**：没有手臂，所以手臂碰柜体、台面、关节限位、IK 可达都没检查；扫行程是运动学的（只动抽屉关节，抽屉里的物体不跟着动，自由物体直接排除）；
抽屉自己的面板被算作障碍（它和手一起动，所以对它的余量沿行程不变）；只用示范的初始状态。

## 5. 结果（102 条 OpenDrawer pretrain 示范，初始状态）

| 把手类别 | 场景数 |
|---|---|
| 闭环长条拉手（loop） | 83 |
| 旋钮（<6 cm） | 12 |
| 实心 / 背板 / 中柱（solid_backing） | 7 |
| 合计 | 102（38 种把手模型，40 个布局、41 个风格） |

**和准备说明的 90 的对比**：准备说明数的是"横杆类"90 条；本表里 83 + 7 = 90。7 条是横杆但窗口判不成环（实心或背板），所以按"窗口"的严格定义，闭环场景是 **83**，不是 90；旋钮 12 条与说明一致。

83 个闭环场景，每个候选的结果（`summary.json`）：

| 候选 | 全行程可行 | 行程中途被挡 | 起点就被挡 | 最小余量 min / 中位数 / max（cm） |
|---|---|---|---|---|
| g1 | 77 | 0 | 6 | −0.76 / 0.76 / 6.12 |
| g2_post_pos | 77 | 0 | 6 | 与 g1 完全相同 |
| g2_post_neg | 77 | 0 | 6 | 与 g1 完全相同 |
| g2_over | 0 | 0 | 83 | −9.04 / −7.57 / −2.53 |

- **g1 与 g2（变体 A，任一端）都全行程可行的场景：77；有候选被挡的场景：6**（g1 与 g2_post 同时被挡，被挡的都是起点就挡，没有中途才挡）。g2_over 在 83 个里都不可行。
- 对不随抽屉动的几何（static）：g1 最小余量 0.38 cm（中位数 2.73 cm），没有一个场景被固定几何挡住；g2_over 有 67 个被固定几何（柜体顶板 `_top`）挡住。
- g1 最小余量和把手环深度的相关系数 0.94（环越浅，余量越小）。
- 6 个被挡的场景（ep 6、7、9、10、59、100）：把手是环深 1.2–2.2 cm 的浅环（CabinetHandle005、007、028、031），挡住的都是**抽屉自己的面板几何 `door_g2`**，穿深 0.16–0.76 cm；
  对固定几何这 6 个都还有 0.84–4.63 cm 的余量。
- 没有"行程中途才被挡"的场景（0/83），所以推荐里没有这一类。

**推断**：g1 和 g2_post 的结果一样，是因为两者的最小余量都由同一个障碍决定——手指尖对抽屉自己的面板（和手一起动，余量沿行程不变）；
g1 的全行程最小余量，在 83 个场景里都等于起点（q=0）处的余量（差 0.00 cm），最小值出现在进度 0 的有 72 个。也就是说，**这个扫描分不开 g1 和 g2_post**；要让 g2 在余量上有区别，需要换一个 g2（比如另一种接近方向），或者把指垫偏移、张开量作为变量。

### 推荐场景（`picks.json`，overlay 在 `overlays/`，副本在 `report/media/weekly_2026_12_07/ring_drawer_demo/sweep/`）

| 角色 | 场景 | 把手 | 数字 |
|---|---|---|---|
| 两个候选都可行，余量大 | ep 43（`stack_04_front_group_1_2`） | CabinetHandle027 | g1、g2_post 全行程可行，最小余量 6.12 cm；g2_over −2.5 cm |
| 候选被挡（起点） | ep 7（`stack_4_right_group_1_2`） | CabinetHandle005（环深 1.2 cm） | g1、g2_post 被 `stack_4_right_group_1_2_door_g2`（抽屉自己的面板）挡住，−0.76 cm |
| 可行但最紧 | ep 101（`stack_3_main_group_2`） | CabinetHandle015 | g1、g2_post 可行，对固定几何只剩 +0.38 cm，最近是 `counter_2_main_group_top_left_1`（台面） |

每张 overlay 三栏：起点、q\* 终点（候选按最小余量着色，有闭合线、滑动轴和终点）、各候选的余量曲线（实线含移动面板，虚线只含固定几何）。

## 6. 准备说明 §5 的两项

### 第 2 项：第二个抓位沿行程的余量；有没有抓位被立板卡住

- g2 的变体 A（`g2_post_pos`、`g2_post_neg`）：83 个场景里余量与 g1 完全相同（最大差 0.00 cm），全行程可行 77，起点被挡 6，原因同上（推断：共同的最近障碍）。
- g2 的变体 B（`g2_over`，穿过环，闭合线沿开抽屉方向）：83 个场景全部不可行，最小余量 −9.04 到 −2.53 cm；最近的部位全是手掌（palm），障碍全是抽屉自己的面板（`door_g1` 73 个、`door_g2` 10 个）。
  对固定几何：16 个场景可行，67 个被柜体顶板（`_top`）挡住。这个候选的手体沿闭合线很宽（我量到约 20.8 cm），环深只有 1.2–6.0 cm，所以放不进去；按现在的定义它不能当第二个抓位。
- "被立板挡住"：对 g1 / g2_post，83 个场景里最近障碍是抽屉自己的面板的有 70 个，别的抽屉门或顶板、侧板有 13 个（但都没有穿入）。没有任何场景里 g1 被固定的立板挡住（static 最小余量 ≥ 0.38 cm）。
  真正被挡的 6 个都是抽屉自己的面板，不是旁边的立板。

### 第 3 项：RoboCasa 能否按指定把手模型生成场景（留出组合用）

**能。** 读代码：`KitchenArena` 接受 `style_id` 为 dict（`kitchen_arena.py`），`load_style_config` 按 `style["cabinet"]["default"]` 列表里的 `CabinetHandleNNN` 条目选把手
（`fixtures/fixture_registry/cabinet.yaml`）。实例化一次作证据：`scripts/rc365/ring_handle_control.py --episode 43`，取该示范的 `ep_meta`，把风格里的把手条目换掉，
`env.reset()` 让 RoboCasa 重新生成场景（不回放保存的 XML），从构建出的模型读目标抽屉的把手：

| 要求的把手 | 构建出的把手 | 抽屉 | 分类 |
|---|---|---|---|
| （原样，027） | CabinetHandle027 | stack_04_front_group_1_2 | loop |
| CabinetHandle004 | CabinetHandle004 | 同一个抽屉 | loop |
| CabinetHandle016 | CabinetHandle016 | 同一个抽屉 | 旋钮（2.7 cm） |
| CabinetHandle012 | CabinetHandle012 | 同一个抽屉 | solid_backing |

限制：只验证了把手模型本身按要求换掉，抽屉、布局不变；一个风格 dict 对整个场景里所有柜体都生效，不是只换目标抽屉。把手尺寸会随抽屉面板尺寸缩放（推断：这次 004 的长度是 16.8 cm，普查里 004 是 21.0 cm；
012 是 16.7 对 20.9 cm）。换把手后物体位置、成功判据是否还成立我没有检查。

## 7. 没做或没验证的

- 手臂、IK、关节限位没有进余量（见 §4 局限）。
- 只扫了初始状态；示范里后来物体被移走或抽屉里放了东西的情况没覆盖。
- g2 的另一种定义没有试；g1 与 g2_post 在这个扫描里不可分，见 §5 推断。
- `ring_handle_control.py` 没有单元测试（需要环境）；它在这次运行里只用 ep 43 试了 3 个把手。
- 扫描没有用 GPU，没有改 `~/affordance-vla`。
