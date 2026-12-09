# Affordance 模块 S3-2：残差深度 map 头、置信度校准、从图像到动作的端到端闭环

日期：2026-12-09　Issue：AFFO-60（AFFO-49 阶段 3 的 S3-2）
代码分支：`agent/vla-engineer/affo-60`　输出：`$W/runs/affordance_module/s3_2_heads_v1/`（头、预测、评估）和 `$W/runs/affordance_module/s3_2_end_to_end_v1/`（帧、记录、闭环）。
命令：`EXPERIMENTS.md` 第 23 节。GPU：头训练 0.17 h + 预测 0.02 h + 小试跑 0.03 h + 闭环 0.75 h，墙钟合计约 0.97 h（批准 ≤ 2 h，全部走共享队列，优先级 164，各 `run_record.json` 有逐条）。

下文「事实」是跑出来的数字，「推断」是没有直接测的解释。

## 1. 结论（事实）

1. **残差深度头：主设置只是小幅提升，远设置和前 30 步提升更明显。** far30（主测试集：没见过的厨房且没见过的实例，541 帧，3 个种子均值 ± 标准差）
   3 cm 命中 16.0 ± 1.0 → **17.3 ± 1.1 %**；接触点深度误差（接触格，中位数）5.0 → 4.9 cm，没有变；点名排第一 62.7 → 64.5 %。
   far15：9.2 → 13.6 %；lead30：8.2 → 11.0 %。真实深度换进去的参考是 46.9 %（S2-1），差距仍然很大。
2. **传感器深度本身不带来增益：** S2-1 已交付的头直接用传感器的每格深度解码，结果和原交付逐位相同（16.0 / 9.2 / 8.2 %，`ref_s2_1_sensor_decode/`）。
   所以 S3-2 的提升来自「重新训练一个预测残差的头」，而不是换了深度来源。
3. **置信度：过于自信，温度标定几乎没用。** 候选置信度对「3 cm 内」的 ECE 0.260 / 0.266 / 0.248（种子 0/1/2），S2-1 dense 为 0.269；
   只用验证集拟合温度（1.08 / 0.84 / 0.84）后 ECE 0.264 / 0.259 / 0.237，变化最多 0.011。每一个置信度箱的命中率都低于置信度（置信度 0.74 的箱命中 0.42）。
4. **端到端闭环（80 个回合，全部在分母里）：成功 17/80，同一批种子下 F 4k 给真值计划是 40/80。** 配对差 −0.29（−0.40 到 −0.19，按回合重采样）；
   两者都成功 16，只有地图计划成功 1，只有真值计划成功 24。第一次交互事件离**真**接触点 3 / 5 cm 内：22 / 36（真值计划 49 / 60）；
   离**给定**的接触点 3 / 5 cm 内：19 / 31（真值计划给的就是真值，49 / 60）。
5. **失败归因（类别相加 = 80）：** 地图错（选出的接触点离真值 > 3 cm）**66**，其中位置对不上（> 10 cm，目标选错）29、位置偏（3–10 cm）37、什么也没解出 0；
   地图对但动作没有跟着走 3；跟着走了但没成功 3；成功 8。地图错的 66 个里仍有 9 个成功。
   置信度对「地图错」的 AUROC **0.60**（0.45 到 0.76；低置信度应表示错）：区间含 0.5，分不开。
6. **按任务：** 用地图计划 / 真值计划的成功数：CoffeeSetupMug 0/4，OpenCabinet 3/5，OpenDrawer 4/6，PickPlaceCounterToCabinet 6/7，PickPlaceCounterToStove 1/4，
   PickPlaceSinkToCounter 3/8，TurnOffStove 0/0（F 4k 连真值计划也不成功），TurnOnSinkFaucet 0/6。

（推断）链路里的瓶颈是图像到接触点：80 个回合里只有 14 个选对了接触点（17.5 %，与头在没见过的厨房上的 17.3 % 一致）；
接触点选对并跟随时 8/11 成功，和真值计划下的整体成功率相当（小样本，不下结论）。深度不是主要误差：深度误差没变，而 3 cm 命中仍只有 17 %，
更可能是接触点在图像里放在哪、哪个候选排第一。

## 2. 做了什么

### 2.1 残差深度头（默认关闭）

- `CellHead(residual=True)`：接触深度 = 传感器在该 14 px 格上的表面深度（格内深度 > 0 的像素的中位数，`affordance_vla/affordance/heads/sensor.py`，不使用实例号，部署时拿得到）+ 头输出的残差。
  默认 `residual=False`，旧的 S2-1 结果不变：`tests/affordance/test_heads.py` 13 个仍通过，S2-1 的头在传感器深度上解码结果与原交付相同（上面第 2 点）。
- 只重训 dense 头，3 个种子；与 S2-1 同一份缓存（`s2_1_heads_v1/cache`，只读）、同一批标签、同一划分。配置 `configs/affordance/s3_2_heads.yaml`。
- 对比表在 far30 / far15 / lead30 三套帧上，指标：3 cm 命中、深度误差、点名排第一，完整表在 `s3_2_heads_v1/eval/s3_2_tables.md`。

### 2.2 在线链路：地图 → record → 21 个数

`affordance_vla/affordance/heads/online.py::OnlineMap`：回合开头两个第三人称视角（224 px，与 S2-1 缓存同一个相机、同一个预处理）→ 同一个冻结的 Qwen3-VL-4B 特征提取（`features_record.json`）
→ 残差 dense 头 → 确定性解码（`decode_head_frame`，解码日志存进 record）→ 按指令选目标（头的选择输出 argmax）→ `interaction_record/v1`。
`affordance_vla/plan/rc365_map_plan.py` 把 record 变成 AFFO-20 的 21 个数（numpy 唯一依赖）。

**坐标系转换（明确写出）。** 三个系：S2-1 帧（渲染时 `mobilebase0_base` 的位姿，头的相机刚性固定其上）、AFFO-20 的底座系（Q7：`state.base_position` / `base_rotation`，比前者在 z 上偏 0.7 m，随机器人移动）、世界系。
地图在回合开头读一次，接触点保存在世界系，每次策略查询时按当前观测的底座位姿转到底座系。`FramePose` 拒绝坐标系标签不对的点（record 的 `meta["frame_tag"]` 也检查）。

**测试：** `tests/plan/test_rc365_map_plan.py`（3 个）；仿真测试 `tests/rc365/test_s3_2_frames_sim.py`（3 个任务）：把仿真器的真值写成 S2-1 帧里的 record，经同一个转换后，
`approach` 切片以外的其余数与 AFFO-20 oracle 计划相等（atol 1e-5），接触点与 oracle 的世界接触点相等（1e-6）；`approach` 切片与不经坐标系转换直接算的相同。
**`approach` 与 oracle 不能逐位相等是定义不同：** S1-1 的进场方向是手的 z 轴，AFFO-20 的 `approach` 是运动方向，且 record 要求闭合线垂直于进场方向，而 oracle 的任务均值不垂直，所以测试先把进场方向正交化。这一点是已知差别，不是被测试掩盖的。

### 2.3 闭环

- 条件：`plan_eval_A` 的 8 个任务 × 前 10 个种子，只做真值计划条件（`given: [true]`），80 个回合。检查点 `s2_2_F_merged_4000`（F 4k，AFFO-55）；与 `s2_2_F_4000_plan_A` 里 `plan_given == true`、`index < 10` 的行逐回合配对（种子相同，脚本检查）。
- 顺序：CPU 渲染 80 个回合开头的两视角（`s3_2_render_frames.py`，渲染可重复，相机与 S2-1 缓存一致）→ GPU 上读图出 record（`s3_2_predict_plans.py`，用验证损失最低的种子 2，在任何闭环数字出来之前选定）→ 闭环客户端读 `plans/<task>_<seed>.json`，
  `PredictedPlanFeed`（默认关闭，`plan.source: predicted`）。每个回合在 `episodes.jsonl` 里记录：predicted record（含解码日志）、候选、选中的序号、21 个数（`plan_first`）、真值接触点和预测接触点（世界系）、
  到真值的距离、第一次事件到真值和预测接触点的距离，以及 `gt_fields`（哪些来自仿真器）和 `frame_match`。
- **来自仿真器（真值）的字段，每个回合都标记在 `plan.gt_fields`：`kind`、`motion`、`turn`（铰链轴不在 map 里，S1-1），以及计划结束的时刻**（oracle 的事件检测：双指夹住物体 5 步，或 3 步手指接触后离开）。
  来自地图的：`reach_far`、`reach_near`、`approach`、`closing`（`plan.map_fields`）。
- 归因分类（`affordance_vla/analysis/s3_2_attribution.py`，`tests/analysis/test_s3_2_attribution.py` 4 个）：地图错（选中的接触点离真值 > 3 cm，或没解出）→ 地图对但没跟随（第一次事件不在预测接触点 3 cm 内，或没有事件）→ 跟随但没成功 → 成功。每个回合恰属一类，由脚本检查总和 = 80。

## 3. 注意（限制，需要一起读）

1. **`plan_eval_A` 是（策略训练时）见过的厨房，而地图头的测试集是没见过的厨房和实例：这是两种不同的泛化。** 闭环里选对接触点的比例（14/80 = 17.5 %，按「选中的那一个候选离 oracle 接触点 ≤ 3 cm」）与头在没见过的厨房上的 3 cm 命中（17.3 %，按帧上候选的口径，S2-1 §3）数字接近，但口径不同，不能互相换算，也不能说明两种泛化难度相同。
2. **oracle 的「真接触点」对抓取类任务是统计均值抓取偏移，不是某次演示的接触点**（AFFO-20 的 oracle 定义）。「地图错」是相对这个 oracle 的接触点量的。
3. **地图只在回合开头读一次**，而头是在 far30 帧（手离接触点 ≥ 30 cm）上训练的，两者吻合；回合中途不再更新。
4. **`kind`、`motion`、`turn` 和计划的结束时刻来自仿真器**，不是预测的；所以这个闭环测的是「从图像得到接触点、进场方向、闭合线」这一段，不是完整的 map → plan。
5. **回合开头的画面与地图读取的画面：** 80 个回合里 5 个（TurnOnSinkFaucet 4 个，PickPlaceSinkToCounter 1 个，水龙头附近的场景）闭环客户端重置后的像素与渲染 map 时的像素哈希不同（`frame_match.pixels` = 75/80）；其中 PickPlaceSinkToCounter 的 1 个底座位姿也不同（`base_body` = 79/80）。
   这 5 个回合都没成功；去掉它们成功数仍是 17/75，所以不改变结论，但这些回合里地图是从略有不同的场景读出来的。原因没有查（推断：水或物体在重置后的沉降）。
6. 一个头种子进闭环（验证最优的种子 2）；一次运行 80 个回合；没有置信度的区间随种子重复。头的对比是 3 个种子。
7. 置信度的 AUROC 是在 80 个回合、66 个正例上算的，区间宽（0.45–0.76）。
8. TurnOffStove 用真值计划时 F 4k 也是 0/10，所以这个任务不能说明地图的好坏。

## 4. 复现

见 `EXPERIMENTS.md` 第 23 节（全部命令）。运行记录：`$W/runs/affordance_module/s3_2_heads_v1/run_record.json`、`.../s3_2_end_to_end_v1/run_record.json`（提交、种子、队列作业、GPU 小时）。
周报章节：`scripts/report/weekly_2026_12_07_affordance_end_to_end.py`，图和视频在 `report/media/weekly_2026_12_07/affordance_end_to_end/`。

## 5. 运行日志（服务器时间，2026-12-09）

| 作业 | 时间 | 说明 |
|---|---|---|
| `164_s3_2_train_heads` | 19:25–19:35，卡 3 | 残差 dense 头 3 个种子 |
| `164_s3_2_predict` | 19:37–19:38，卡 3 | 80 个回合开头的 record |
| `164_s3_2_smoke` | 19:40–19:42，卡 3 | 1 个回合（OpenDrawer）端到端试跑，输出 `closed_loop/s3_2_smoke/`，不计入结果 |
| `164_s3_2_eval` | 19:43–20:28，卡 3 | 80 个回合，12 个仿真客户端，退出码 0 |

闭环作业开始前已检查队列：运行中只有 S3-1 的 `train` 和 `edit_infer` 作业，没有 `*eval*` 作业。AFFO-20/53/54/55 的输出没有改动，没有删除任何检查点或数据。

## 6. 没有验证的

- 没有用多个头种子重复闭环；没有重复运行同一闭环来量化仿真的随机性。
- 5 个像素不一致的回合的原因没有查。
- 没有试 temperature 以外的校准方法，也没有把置信度用于选择（比如换掉置信度最低的候选）。
- 没有做「没见过的厨房」上的闭环（需要 AFFO-20 以外的评测场景）。
