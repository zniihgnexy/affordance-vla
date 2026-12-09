# Affordance 模块 S3-V：R0 可视化审核包（学出来的 map 在实际使用中的样子）

日期：2026-12-09　Issue：AFFO-65（AFFO-49 阶段 3 的 S3-V，只用 CPU）
代码分支：`agent/vla-engineer/affo-65`（从 `affo-60` 的 `c44fd38` 起）。
命令：`EXPERIMENTS.md` 第 24 节。输出：`$W/runs/affordance_module/s3_v_review_v1/`（`maps/`、`replay/`、`bundle/`、`logs/`）。
notebook：`report/experiments/2026-12-09_affordance_R0_review.ipynb`；图和视频：`report/media/2026-12-09_affordance_R0_review/`（`bundle/` 是 Mac 上重跑要用的数据包，21 MB）。
周报小节：`scripts/report/weekly_2026_12_07_affordance_r0_review.py`（图 `report/media/weekly_2026_12_07/affordance_r0_review/flow.png`）。

下文「事实」是跑出来的数字，「推断」是没有直接测的解释。

## 1. 结论

1. **map 热图面板（B 面板）和视频里的 map 叠加没有画。** 80 个回合开头的稠密 map 没存；CPU 重算可行，但重算结果与 `plans/*.json` 对不上 1 mm，按 issue 的规则不画（第 3 节）。要补需要在 GPU 上重跑一次同一条链路，约 2 分钟、一张卡；脚本写好了，没有提交，等 VLA Lead 批准。
2. **其余面板都画了：** A 输入、C 解码、D 3D、E 记录→计划、F 动作、G 结果与关键帧。画了 43 个回合（A 类 18 + A+B 重复 14 + B 类 11），24 个有仿真状态的回合有视频和 4 个关键帧；其余 19 页的关键帧写「no states」。80 个回合全部在总表和缩略页里。
3. **S3-2 的数字在这份包里重新算过，一致（事实）：** 地图计划成功 17/80，真值计划 40/80；选中的接触点 ≤ 3 cm 的 14，位置偏（3–10 cm）37，选错目标（> 10 cm）29；归因 66 / 3 / 3 / 8；`frame_match` 75/80，5 个不一致的回合页眉标红。
4. **从图上能看出来的（事实）：** 失败主要在「选了错的接触点」：29 个回合选到别的地方，夹爪离真接触点的距离全程在 3 cm 线之上（流程总览下半部是一例）。在「记录错」的 66 个回合里，对的位置（≤ 3 cm）出现在候选里的只有 6 个，其余 60 个候选里根本没有；29 个「选错目标」的回合里，夹爪离真接触点的最近距离全部 > 3 cm。

（推断）这份包能回答「解码选没选对、动作有没有跟着走」，回答不了「高分区是不是落在把手上」——那一项要等 B 面板。

## 2. 选回合的规则（看结果之前定的，代码就是规则）

`affordance_vla/viz/r0_select.py` 的 `select`：
- **A 类：** 每个任务按种子顺序（`index` 0–3）取前 4 个，共 32 个。`index` 0–2 有仿真状态（S3-2 只存了 24 个回合的状态）。
- **B 类：** 地图计划和真值计划结果不一致的回合，每个任务最多 8 个，按种子顺序；与 A 类重复的记 `A+B`，只画一次。
- **总表：** 80 个回合全部在 notebook 第 2 节的表里（`id`、任务、种子、`index`、两个计划的结果、归因、选中点误差、有无状态、是否画了、组、`frame_match`），同样的数据在 `bundle/index.json` 的 `table`。
- **没有成功或没有失败的格：** 在 `index.json` 的 `empty_cells` 里（CoffeeSetupMug、TurnOnSinkFaucet、TurnOffStove 的地图计划回合全部失败，没有「成功」对照）。
- **汇总图里的回合不是挑的：** 流程总览的两个回合是已画回合里按（任务、种子序号）顺序第一个成功的和第一个「选错目标」的且有仿真状态的；每个任务的典型「地图错」回合是按种子顺序的第一个选中点 > 3 cm 的。

## 3. 补 map 的方法和一致性检查

**做法：** `scripts/affordance/r0_recompute_maps.py`。对每个回合，把 `frames/*.npz` 的两路画面走与 S3-2 预测时同一条链路（`OnlineMap`：冻结的 Qwen3-VL-4B 特征 → `dense_s2.pt`（进闭环的种子 2）→ `decode_head_frame` → 指令选目标），设备 CPU，dtype bf16（GPU 那次也是 bf16），再与 `plans/*.json` 里的候选和选中的接触点逐点比。保存每个回合的稠密输出（分数、方向、进场、接触深度、偏移、置信度）。
两种指令向量：`cache` 用 S2-1 缓存里已有的标准化向量（GPU 当时用的；不在缓存里的指令用 CPU 模型），`model` 全部用 CPU 模型（373 条指令的统计量要 CPU 前向约 7.5 分钟，缓存在 `maps/text_stats_cpu_bf16.npz`）。

**判据（issue 验收 3）：** 候选个数相同、选中的候选相同、点误差 ≤ 1 mm。

| 指令向量 | 回合 | 候选个数相同 | 选中候选相同 | 选中点 ≤ 1 mm | 全部候选 ≤ 1 mm 且选中相同 | 选中点误差 中位 / 90 分位 / 最大 (mm) | 每回合秒 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cpu_bf16_text_cache | 80 | 76 | 66 | 28 | 0 | 1.15 / 3.04 / 20.0 | 2.8 |
| cpu_bf16_text_model | 80 | 76 | 66 | 28 | 0 | 1.15 / 3.04 / 20.0 | 4.1 |

（表里的数由 notebook 第 2 节的「补 map 的一致性检查」按 `bundle/consistency.json` 重新算出，这里抄自那张表。）

**结论（事实）：** CPU 可行（每回合 3–4 秒，80 个回合一次 4–6 分钟，远小于「1 分钟一张或 2 小时合计」的上限），但**不一致**：只有 28/80 的选中点在 1 mm 内，没有一个回合的全部候选都在 1 mm 内，最大差 20 mm，4 个回合候选个数不同，14 个回合选中的候选不同。所以 B 面板和视频里的 map 叠加留空，页面上写明原因，不用不一致的 map 凑数。
**（推断）** CPU 和 GPU 上 bf16 的舍入不同，冻结特征有细微差别，传到解码（NMS、选中）里变成毫米级位移，个别回合换了候选。两种指令向量得到同样的汇总，是因为 80 个回合里的 38 条指令中只有 4 条不在缓存里；逐回合的原始输出在 67 个回合里不同，但选中点的差相同——这一点没有再追下去。
**要补什么：** 用 `--device cuda` 在 GPU 上重跑同一条链路，约 2 分钟一张卡，走队列（`scripts/affordance/run_r0_recompute_gpu.sh`，没有提交）；跑完后若与 `plans/*.json` 一致 ≤ 1 mm，用 `r0_make_bundle.py --maps <目录>` 补进数据包，重跑 notebook 即可画出 B 面板。这是需要 VLA Lead 批准的决定。

## 4. 缺的数据

| 缺什么 | 影响 | 要补需要什么 |
| --- | --- | --- |
| 80 个回合开头的稠密 map | B 面板、视频里的 map 叠加空着 | GPU 重算约 2 分钟（见上） |
| 每次重新规划的 16 步动作块 | F 面板「action chunks」写 no data | S3-2 没存；要补需要重跑闭环（约 45 分钟 GPU），不建议 |
| 56 个回合的仿真状态（`index` ≥ 3） | 没有视频、关键帧；距离曲线按「底座没动」近似 | S3-2 只存了 24 个回合的状态；要补需要重跑这些回合 |
| 物体轮廓 / 实例号 | D 面板、B 面板的真值只画接触点和方向，没有物体轮廓；指令里的实例名页眉写「not named in the data」 | 数据里没存实例号 |
| 计划期间底座的移动 | 无状态回合的距离曲线是近似的 | 对照：有状态的 24 个回合（48 次运行）里底座在整个回合里最多移动 9.5 cm，中位 0.9 cm，87% 在 5 cm 内（推断：其余回合量级相近） |

## 5. 画了什么（对照审核标准 v1）

每个画了的回合一页，7 个面板：A 两路画面和指令；B map（预测在上、真值在下，两路画面、5 列）——**空，写明原因**；C 解码候选（灰）、选中（红）、真值（绿）、按误差着色（≤ 3 cm 命中、3–10 cm 位置偏、> 10 cm 选错目标）；D 3D（正面、俯视，底座系，真值和选中点、方向、误差）；E 两张表（`interaction_record/v1` 与 21 个数的计划：字段、预测、真值、误差、单位、坐标系、来源；模拟器补的 9 个数黄底）；F 动作（夹爪路径、到给定/真接触点的距离曲线和 3/5 cm 线、第一次交互、计划结束、夹爪开合；16 步动作块 no data）；G 结果、归因判据数字、4 个关键帧（接近、接触、碰后 1 s、结束）。固定配色：真值绿、模型红、计划蓝、路径橙、未选候选灰、模拟器补的字段黄底。
视频：`report/media/.../replay/<id>.mp4`，24 个，左边地图计划、右边同种子的真值计划，10 fps，≤ 20 s，每个 < 0.52 MB（上限 5 MB）。
汇总图在 notebook 最前面：流程总览、接触点误差分布（按任务，3 cm 和 10 cm 线）、归因图、每个任务一个「地图错」的典型回合；核对清单在最后，每项附图上看到的。

## 6. 运行记录

时区：服务器是 UTC+8，下面的时间是服务器时间（2026-12-10 凌晨，对应 12-09 的工作）。
- **代码：** 新文件，没改已有文件的行为：`affordance_vla/viz/r0_*.py`（14 个）、`scripts/affordance/r0_recompute_maps.py`、`scripts/affordance/run_r0_recompute_gpu.sh`、`scripts/rc365/r0_replay_states.py`、`scripts/report/{r0_make_bundle,build_r0_review,r0_review_text,weekly_2026_12_07_affordance_r0_review}.py`、`tests/viz/test_r0_select.py`、`tests/viz/test_r0_review.py`。**对已有文件的两处改动：** `EXPERIMENTS.md` 加第 24 节；`pyproject.toml` 的 `[tool.ruff.lint.per-file-ignores]` 为这些新文件放开 E501（图标签和中文说明是长字符串，与已有的 `build_*.py`、`weekly_*.py` 同一做法）。
- **测试：** 服务器 `pytest` 849 passed，2 skipped（其中本包新增 `tests/viz/test_r0_*.py` 14 个）；`ruff check .` 全仓通过；每个手写源文件 ≤ 500 行（最长 `r0_summary.py` 276 行）。
- **补 map（CPU）：** `python scripts/affordance/r0_recompute_maps.py --device cpu --text cache model`，8 线程，一个进程；两种指令向量各 80 个回合，合计 222 s（cache）和 331 s（model）加 7.5 分钟的指令统计，结束于 01:34。
- **重放（CPU，osmesa）：** 8 个进程（每个任务一个，PID 291417–291424），各重放该任务 `index` 0–2 的地图计划和真值计划，约 9 分钟（01:31–01:41 左右），日志 `logs/replay_<task>.log`；48 条轨迹、192 张关键帧、24 个视频。并行进程数 8（≤ 12），服务器负载 130 左右（AFFO-59/62/63 在跑），没有杀任何进程。
- **数据包：** `python scripts/report/r0_make_bundle.py --out $W/runs/affordance_module/s3_v_review_v1/bundle`，5 秒，21 MB（≤ 50 MB）。
- **notebook（Mac，`affordance-vla-sim`，无窗口）：** `python scripts/report/build_r0_review.py`，约 1 分钟（< 10 分钟），不连 NAS。
- **GPU：0。** 没有提交任何队列作业。
- commit：见 AFFO-65 的交付评论。

## 7. 事实与推断

- **事实：** 第 1、3、4 节的数；`frame_match` 75/80；S3-2 的数在这份包里重新算过且一致；CPU 重算与 GPU 保存的计划不一致。
- **推断：** 不一致来自 CPU/GPU 的 bf16 舍入；无状态回合的距离曲线误差与有状态的相近；「候选里没有对的位置」是事实（6/66），它的原因（热图没把高分放在对的位置，还是解码的 NMS 和深度把候选推偏）本包没有验证，要看 B 面板；进场方向 ≤ 20° 的只有 8/80，这是定义不同的结果（记录里的进场方向与真值的定义不是同一个量），不要当作模型错。
- **没验证：** B 面板（高分区是否落在把手、杯把、旋钮上）。
