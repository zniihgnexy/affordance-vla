# Affordance 模块 S3-V：R0 可视化审核包（学出来的 map 在实际使用中的样子）

日期：2026-12-09（第 1 轮），2026-12-10（第 2 轮：补 map 热图）　Issue：AFFO-65（AFFO-49 阶段 3 的 S3-V）
代码分支：`agent/vla-engineer/affo-65`（从 `affo-60` 的 `c44fd38` 起；第 1 轮 commit `15d86b5`，第 2 轮 commit 见交付评论）。
命令：`EXPERIMENTS.md` 第 24 节。输出：`$W/runs/affordance_module/s3_v_review_v1/`（`maps/` 第 1 轮 CPU 重算，`maps_gpu/` 第 2 轮 GPU 重算，`replay_v3/`、`bundle_v2/`、`logs/`；第 1 轮的 `replay/`、`replay_v2/`、`bundle/` 没有动）。
notebook：`report/experiments/2026-12-09_affordance_R0_review.ipynb`；图和视频：`report/media/2026-12-09_affordance_R0_review/`（共 35.4 MB，其中 `bundle/` 是 Mac 上重跑要用的数据包，17.2 MB）。
周报小节：`scripts/report/weekly_2026_12_07_affordance_r0_review.py`（图 `report/media/weekly_2026_12_07/affordance_r0_review/flow.png`）。

下文「事实」是跑出来的数字，「推断」是没有直接测的解释。

## 1. 结论

1. **map 热图面板（B 面板）和视频里的 map 叠加画出来了（第 2 轮）。** 在 GPU 上用与 S3-2 预测同样的设备和精度重算 80 个回合的稠密 map，再解码，与 `plans/*.json` 逐回合比对：**80/80 候选个数、选中候选、选中点（最大差 0.00 mm）全部相同**，所以 80 个回合的 map 都可信；画了 43 个精选回合（43 页）的 B 面板。逐回合的 80 行比对表在 notebook 第 2 节（不匹配的行标红；这次没有红行）。
2. **7 个面板都画了：** A 输入、B map、C 解码、D 3D、E 记录→计划、F 动作、G 结果与关键帧。24 个有仿真状态的回合有视频和 4 个关键帧（视频左边的地图计划叠加了高分格）；其余 19 页的关键帧写「no states」。80 个回合全部在总表和缩略页里。
3. **S3-2 的数字在这份包里重新算过，一致（事实）：** 地图计划成功 17/80，真值计划 40/80；选中的接触点 ≤ 3 cm 的 14，位置偏（3–10 cm）37，选错目标（> 10 cm）29；归因 66 / 3 / 3 / 8；`frame_match` 75/80，5 个不一致的回合页眉标红。
4. **从 B 面板能看到的（事实，43 个画了 map 的回合）：** 分数最高的格的接触点离真接触点 ≤ 3 cm 的只有 7，3–10 cm 的 12，> 10 cm 的 24（中位 23 cm）；至少有一个高分格（分数 ≥ 0.5）落在真接触点 10 cm 内的有 40/43，但高分格里落在这 10 cm 内的只占中位 13%（每个回合中位 28/512 格 ≥ 0.5）。即真接触点附近多数有亮格，高分区是散开的一大片，分数最高的地方多数不在真接触点上；按核对清单第 1 项「分数最高的区域在把手、杯把或旋钮上」，**不符合**。
5. **从图上能看出来的（事实）：** 失败主要在「选了错的接触点」。在「记录错」的 66 个回合里，对的位置（≤ 3 cm）出现在候选里的只有 6 个，其余 60 个候选里根本没有。**（推断）** 选错目标的原因在 map 本身（高分区不在对的位置，或被别处更高的分数压过），不在后面的解码规则：解码只能从 map 的高分格里选。

## 2. 选回合的规则（看结果之前定的，代码就是规则）

`affordance_vla/viz/r0_select.py` 的 `select`：
- **A 类：** 每个任务按种子顺序（`index` 0–3）取前 4 个，共 32 个。`index` 0–2 有仿真状态（S3-2 只存了 24 个回合的状态）。
- **B 类：** 地图计划和真值计划结果不一致的回合，每个任务最多 8 个，按种子顺序；与 A 类重复的记 `A+B`，只画一次。
- **总表：** 80 个回合全部在 notebook 第 2 节的表里（`id`、任务、种子、`index`、两个计划的结果、归因、选中点误差、有无状态、是否画了、组、`frame_match`、map 比对结果），同样的数据在 `bundle/index.json` 的 `table`。
- **没有成功或没有失败的格：** 在 `index.json` 的 `empty_cells` 里（CoffeeSetupMug、TurnOnSinkFaucet、TurnOffStove 的地图计划回合全部失败，没有「成功」对照）。
- **汇总图里的回合不是挑的：** 流程总览的两个回合是已画回合里按（任务、种子序号）顺序第一个成功的和第一个「选错目标」的且有仿真状态的；每个任务的典型「地图错」回合是按种子顺序的第一个选中点 > 3 cm 的。

## 3. 补 map 的方法和一致性检查

**做法：** `scripts/affordance/r0_recompute_maps.py`。对每个回合，把 `frames/*.npz` 的两路画面走与 S3-2 预测时同一条链路（`OnlineMap`：冻结的 Qwen3-VL-4B 特征 → `dense_s2.pt`（进闭环的种子 2）→ `decode_head_frame` → 指令选目标），再与 `plans/*.json` 里的候选和选中的接触点逐点比。保存每个回合的稠密输出（分数、方向、进场、接触深度、偏移、置信度）。

**判据（issue 验收 3）：** 候选个数相同、选中的候选相同、选中点误差 ≤ 1 mm。对得上的回合才画 B 面板和视频里的 map 叠加；对不上的不画，在总表里标红，写误差和原因；对得上不到 75 个就停下，不画。

**第 1 轮（CPU，没采用）：** CPU bf16 重算每回合 3–4 秒，但与保存的计划对不上。**第 2 轮（GPU，采用）：** 同一脚本加 `--device cuda --out .../maps_gpu`，走共享队列。

| 变体（设备_精度_指令向量） | 回合 | 候选个数相同 | 选中候选相同 | 选中点 ≤ 1 mm | 全部候选 ≤ 1 mm 且选中相同 | 选中点误差 中位 / 90 分位 / 最大 (mm)（选中候选相同的回合里算） | 每回合秒 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| cpu_bf16_text_cache | 80 | 76 | 66 | 28 | 0 | 1.15 / 3.04 / 20.01 | 2.8 |
| cpu_bf16_text_model | 80 | 76 | 66 | 28 | 0 | 1.15 / 3.04 / 20.01 | 4.1 |
| **cuda_bf16_text_model（采用）** | 80 | **80** | **80** | **80** | **80** | **0.00 / 0.00 / 0.00** | 0.3 |

（表里的数由 notebook 第 2 节按 `bundle_v2/consistency.json` 重新算出，这里抄自那张表；80 行的逐回合表也在 notebook 第 2 节，原始数据 `maps_gpu/cuda_bf16_text_model/compare.json`。）

**GPU 作业（事实）：** 队列作业 `164_r0_recompute.sh`，优先级 164，卡 1，队列时间 12-10 18:20 → 18:21（队列时钟；NAS 时钟比服务器快约 5 分钟），约 59 秒，**约 0.016 GPU 小时**（上限 0.1）。只提交了这一次。写入新目录 `maps_gpu/cuda_bf16_text_model/`（80 个 `.npz` + `compare.json`）；`maps/` 和 `s3_2_end_to_end_v1/` 没有改动。
**（推断）** CPU 和 GPU 上 bf16 的舍入不同，冻结特征有细微差别，传到解码（NMS、选中）里变成毫米级位移，个别回合换了候选；同设备同精度的 GPU 重算与保存的计划逐位相同，支持这个解释。

## 4. 缺的数据

| 缺什么 | 影响 | 要补需要什么 |
| --- | --- | --- |
| 每次重新规划的 16 步动作块 | F 面板「action chunks」写 no data | S3-2 没存；要补需要重跑闭环（约 45 分钟 GPU），不建议 |
| 56 个回合的仿真状态（`index` ≥ 3） | 没有视频、关键帧；距离曲线按「底座没动」近似；视频里没有 map 叠加 | S3-2 只存了 24 个回合的状态；要补需要重跑这些回合 |
| 物体轮廓 / 实例号 | D 面板、B 面板的真值只画接触点和方向，没有物体轮廓；指令里的实例名页眉写「not named in the data」 | 数据里没存实例号 |
| 计划期间底座的移动 | 无状态回合的距离曲线是近似的 | 对照：有状态的 24 个回合（48 次运行）里底座在整个回合里最多移动 9.5 cm，中位 0.9 cm，87% 在 5 cm 内（推断：其余回合量级相近） |
| 没有接触事件的回合 | G 的关键帧「contact」取的是夹爪离给定接触点最近的那一帧，不是接触 | 帧上写明 `no contact: closest approach X cm`（48 组关键帧里 7 组因此取到同一帧）；「approach」若夹爪始终没进 10 cm，写 `never within 10 cm` |

## 5. 画了什么（对照审核标准 v1）

每个画了的回合一页，7 个面板：A 两路画面和指令；B map（预测在上、真值在下，两路画面、5 列：分数、闭合轴、进场、接触深度、置信度）；C 解码候选（灰）、选中（红）、真值（绿）、按误差着色（≤ 3 cm 命中、3–10 cm 位置偏、> 10 cm 选错目标）；D 3D（正面、俯视，底座系，真值和选中点、方向、误差）；E 两张表（`interaction_record/v1` 与 21 个数的计划：字段、预测、真值、误差、单位、坐标系、来源；模拟器补的 9 个数黄底）；F 动作（夹爪路径、到给定/真接触点的距离曲线和 3/5 cm 线、第一次交互、计划结束、夹爪开合；16 步动作块 no data）；G 结果、归因判据数字、4 个关键帧（接近、接触、碰后 1 s、结束）。固定配色：真值绿、模型红、计划蓝、路径橙、未选候选灰、模拟器补的字段黄底。
视频：`report/media/.../replay/<id>.mp4`，24 个，左边地图计划（叠加 map 高分格）、右边同种子的真值计划，10 fps，≤ 20 s，共 4.0 MB，最大 0.26 MB（上限 5 MB）。
汇总图在 notebook 最前面：流程总览（B 列已填）、接触点误差分布（按任务，3 cm 和 10 cm 线）、归因图、每个任务一个「地图错」的典型回合（叠加 map 热图 > 0.3）；核对清单在最后，每项附图上看到的。

**媒体大小（第 2 轮要求 ≤ 40 MB，整个包 ≤ 约 50 MB）：** `report/media/2026-12-09_affordance_R0_review/` 共 **35.38 MB**（第 1 轮 74 MB）：页 8.8 MB（JPEG 质量 70）、缩略页 1.0 MB、汇总图 1.5 MB（PNG）、`replay/` 7.4 MB（视频 4.0 MB，crf 30，长度不变；关键帧 JPEG 质量 82）、`bundle/` 17.2 MB（JSON 压成 `.gz`，没有画 map 的回合不带深度）。

## 6. 交付自检（审核标准 v1 第 5 节）

- [x] 每一页都有第 1 节的页眉，配色按第 1 节；缺的面板写了「无数据：原因」（动作块、无状态回合的关键帧、无接触的关键帧）。
- [x] 精选页有 A–G 七个面板和视频（视频只有 24 个有仿真状态的回合；其余 19 页写 no states）。
- [x] `frame_match` 不一致的 5 个回合页眉标红，总表单列一列。
- [x] 全量缩略页覆盖 80 个回合；选回合的规则和代码在 notebook 第 2 节（不是第 1 页，标准写的是「开头」；汇总图在它前面）。
- [x] notebook 由 `scripts/report/build_r0_review.py` 生成并执行（1 分钟，无报错输出）；媒体在 `report/media/`。
- [x] 关键图（流程总览、典型「地图错」、核对清单截图）贴在交付评论里；精选页在 notebook 里。
- [x] 第 6 节清单要用到的数已写在 notebook 第 1 节的表里（含 B 面板的数）。

## 7. 运行记录

时区：服务器是 UTC+8，下面的时间是服务器时间。
- **代码：** 新文件：`affordance_vla/viz/r0_*.py`（含第 2 轮的 `r0_map_numbers.py`）、`scripts/affordance/r0_recompute_maps.py`、`scripts/affordance/run_r0_recompute_gpu.sh`、`scripts/rc365/r0_replay_states.py`、`scripts/report/{r0_make_bundle,build_r0_review,r0_review_text,weekly_2026_12_07_affordance_r0_review}.py`、`tests/viz/test_r0_select.py`、`tests/viz/test_r0_review.py`。**对已有文件的两处改动（第 1 轮已报告）：** `EXPERIMENTS.md` 第 24 节（第 2 轮加了 GPU 命令、replay_v3、bundle_v2）；`pyproject.toml` 的 `[tool.ruff.lint.per-file-ignores]` 为这些新文件放开 E501。
- **测试：** 服务器 `pytest` 858 passed，2 skipped（本包 `tests/viz/test_r0_*.py` 共 52 个）；`ruff check .` 全仓通过；每个手写源文件 ≤ 500 行（最长 `r0_summary.py` 286 行）。
- **GPU 重算：** 见第 3 节；命令 `bash scripts/server/submit_queue_job.sh 164 r0_recompute 16000 1 "cards=0 1 2 3 5 6 7" -- bash $PWD/scripts/affordance/run_r0_recompute_gpu.sh --out runs/affordance_module/s3_v_review_v1/maps_gpu`。
- **重放（CPU，osmesa）：** 每个任务一个进程，共 8 个（≤ 12），用 GPU 的 map 重放 `index` 0–2 的地图计划和真值计划，输出 `replay_v3/`，日志 `logs/replay_v3_<task>.log`；第 1 轮的 `replay/` 和中间版本 `replay_v2/` 保留。环境：`source envs/server/project_env.sh rc365; export PYTHONPATH=$PWD:$W/repos/starVLA_rc365:$PYTHONPATH; "$RC365_PYTHON" scripts/rc365/r0_replay_states.py`。
- **数据包：** `python scripts/report/r0_make_bundle.py --out $W/runs/affordance_module/s3_v_review_v1/bundle_v2`，17 MB。
- **notebook（Mac，`affordance-vla-sim`，无窗口）：** `python scripts/report/build_r0_review.py`，约 1 分钟，不连 NAS。
- commit：见 AFFO-65 的交付评论。

## 8. 事实与推断

- **事实：** 第 1、3、4 节的数；`frame_match` 75/80；S3-2 的数在这份包里重新算过且一致；GPU 重算与 `plans/*.json` 80/80 相同（0.00 mm）；CPU 重算对不上；B 面板的 7 / 12 / 24 和 40/43。
- **推断：** CPU/GPU 不一致来自 bf16 舍入；无状态回合的距离曲线误差与有状态的相近；选错目标的原因在 map（热图的高分区散开、不在对的位置上），不在解码规则——本包没有做单独的消融去验证；进场方向 ≤ 20° 的只有 8/80，这是定义不同的结果（记录里的进场方向与真值的定义不是同一个量），不要当作模型错。
- **没验证：** 高分区之外，map 为什么把分数给了台面前沿和下柜（没有逐格数）；有仿真状态的回合只有 24 个，其余 19 页的视频和关键帧没有。
