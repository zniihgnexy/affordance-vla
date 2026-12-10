# 类别泛化 S5-2：路线 B，类别 3D map 配准，加两条路线共用的离线基准

AFFO-71（AFFO-49 阶段 5 的 S5-2），VLA Engineer，2026-12-10。分支 `agent/vla-engineer/affo-71`（从 `a340a27` 起）。命令登记在 `EXPERIMENTS.md` 第 28 节。
问题：不训练任何东西，只用深度把 S4-1 的类别 map 贴到观测到的杯子上，读出的接触点能不能达到 3 cm？和 S3-2 的残差深度头、和“真值 map 的往返上限”比怎么样？
同一份基准也给 AFFO-72（路线 A）用。S3-2 链和评测封装的文件没有改（`git diff --name-status a340a27 HEAD` 全是新增文件）。

**一句话结论（事实）：B-geo 过线。** M_tall_thin 上 B-geo 3 cm 命中 41/60 = 68.3 %（线 ≥ 50 %），错目标 2/60 = 3.3 %（线 ≤ 10 %）。S3-2 头同一格 0/60，错目标 35/60。
B-geo 只读两张深度图；检查脚本把实例信息全部拿掉后，120 帧的预测逐字节不变。

## 1 数字（基准帧，60 帧一格，每帧是 S4-0 种子重置后的第一帧）

三类：命中 ≤ 3 cm / 偏 3–10 cm / 错目标 > 10 cm。没有答案（把手看不见、没有簇配得上杯子）按错目标计，不猜。

| 格子 | 档 | 命中 / 偏 / 错 | 命中率 | 错目标率 | 没有答案 | 误差中位数 cm | 闭合线中位数 ° | 接近方向中位数 ° |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| M_seen | **B-geo（主档）** | 44 / 15 / 1 | 73.3 % | 1.7 % | 1 | 1.24 | 8.8 | 8.8 |
| M_seen | B-oracle（上界） | 42 / 17 / 1 | 70.0 % | 1.7 % | 1 | 1.34 | 10.8 | 9.8 |
| M_seen | S3-2 头 | 1 / 28 / 31 | 1.7 % | 51.7 % | 0 | 11.58 | 74.9 | 58.5 |
| M_seen | 真值 map 往返 | 59 / 0 / 1 | 98.3 % | 1.7 % | 1 | 0.49 | 0.0 | 0.0 |
| M_tall_thin | **B-geo（主档）** | 41 / 17 / 2 | 68.3 % | 3.3 % | 2 | 2.03 | 9.6 | 10.1 |
| M_tall_thin | B-oracle（上界） | 44 / 15 / 1 | 73.3 % | 1.7 % | 1 | 1.93 | 10.4 | 10.4 |
| M_tall_thin | S3-2 头 | 0 / 25 / 35 | 0.0 % | 58.3 % | 0 | 11.43 | 69.2 | 40.2 |
| M_tall_thin | 真值 map 往返 | 60 / 0 / 0 | 100 % | 0 % | 0 | 0.54 | 0.0 | 0.0 |
| D_seen（辅助，抽屉） | S3-2 头 | 10 / 32 / 18 | 16.7 % | 30.0 % | 0 | 6.25 | 13.4 | 8.1 |
| D_seen（辅助，抽屉） | 真值 map 往返 | 59 / 0 / 1 | 98.3 % | 1.7 % | 1 | 0.58 | 0.0 | 0.0 |

路线 B 只做杯子（S4-1 的 `mug_handle` 模型），D_seen 没有 B 档。

配对差（方法 − S3-2 头，逐帧，10000 次固定种子 `20261210` 的自助，95 % 区间，点数）：

| 格子 | 档 | 命中率差 | 错目标率差 | 误差差 cm |
| --- | --- | --- | --- | --- |
| M_seen | B-geo | +71.7 [+60.0, +83.3] | −50.0 [−61.7, −38.3] | −28.7 [−36.2, −21.5] |
| M_seen | B-oracle | +68.3 [+56.7, +80.0] | −50.0 [−61.7, −38.3] | −28.7 [−36.2, −21.4] |
| M_seen | 往返 | +96.7 [+91.7, +100.0] | −50.0 [−61.7, −38.3] | −30.1 [−37.6, −22.9] |
| M_tall_thin | B-geo | +68.3 [+56.7, +80.0] | −55.0 [−68.3, −40.0] | −26.5 [−33.6, −19.5] |
| M_tall_thin | B-oracle | +73.3 [+61.7, +83.3] | −56.7 [−70.0, −43.3] | −25.9 [−32.9, −19.0] |
| M_tall_thin | 往返 | +100.0 [+100.0, +100.0] | −58.3 [−70.0, −45.0] | −27.4 [−34.4, −20.4] |

**事实：** B-geo 和 B-oracle 在两格上差 ≤ 3 帧（M_seen 44 对 42；M_tall_thin 41 对 44），区间大幅重叠。给出目标的点没有让配准变好多少，所以 B-geo 的限制不在“找哪个杯子”（只有 2 帧没有答案），在配准之后读出的位置。
**事实：** M_tall_thin 的 B-geo 命中率（68.3 %）比 M_seen（73.3 %）低 5 点，没有像 S4-0 里底座策略那样掉得多（那里 57 % → 28 %）；两格相差在 60 帧的区间内分不开。
S3-2 头对 M_seen 本来就接近 0（1/60），所以“tall_thin 掉分”在这个头上看不出来（推断：头在这些帧上本来就不准；它的候选里离真接触点最近的一个中位数 4.9 cm（M_seen）、5.8 cm（M_tall_thin），≤ 10 cm 的有 93 % 和 83 %，位置大体对，选和精度不对）。

## 2 基准（所有人共用）

- **帧：** `M_seen`、`M_tall_thin` 各 60 帧，`D_seen` 60 帧（辅助）；种子 `episode_seed(4000, task, i)`，每帧是 S4-0 种子重置后的第一帧（`VariantEnv`）。
- **每帧：** 两个相机 224 px 的 RGB、深度、K、T，分割（geom id 和目标 mask）、真值记录、目标名和缩放、真值类别框架（原点、三轴、比例、把手伸出量）、`describe`。文件布局见 `affordance_vla/affordance/s5_bench.py`；`NOT_INPUTS` 列出预测不许读的键。
- **清单：** `manifest.json` 里每个文件的 SHA-256；清单本身 `28e37a2b96c3f77ce0c67f44e488b3399bc1d7166908b6d7bcf411b91282a0d0`；`python scripts/affordance/s5_bench_manifest.py --verify` 打印 `hashes match`。
- **打分脚本：** `affordance_vla/affordance/s5_score.py`（numpy，对预测文件逐帧算；三类、接触误差 cm、3 cm 命中率、闭合线和接近方向角、配对差和自助区间）；`scripts/affordance/s5_bench_score.py`。预测文件的格式：`{"record": interaction_record/v1 或 null, "status": ok | handle_not_visible | no_target | no_record, "info": {...}}`。
- **预先登记的参数：** `configs/affordance/s5_score.yaml`（过线、三类阈值、自助设置、选页规则）；`configs/affordance/s5_register.yaml`（路线 B 的参数）。
- **参照（i）S3-2 头：** 同一个头（`train_record.json` 里验证损失最低的种子 2）、同一条部署路径（`heads/online.py`）在 180 帧上的预测，队列作业 `164_s5_2_s32_head`，卡 2，01:11–01:12（CST 12-11），约 40 秒推理。输入只用 `s5_bench.load_inputs`。
- **参照（ii）真值 map 往返：** 把真值标签画成 map（像素分辨率，带接触深度和 3D 层）→ 16 px 格子加偏移 → 用部署的解码器解码（`s5_bench_roundtrip.py`，CPU）。上限 M 格 98–100 %、D_seen 98 %：格式本身几乎不丢信息。

## 3 路线 B：做法

文件（全是新增）：`affordance_vla/affordance/category_register.py`（点云操作）、`category_register_pred.py`（框架、读标签、候选选择）、`scripts/affordance/s5_2_register.py`。

1. 两张深度图抬到 base 系，裁到工作区；
2. 台面高度：台面高度窗里点数最多的直方柱，再取其中位数；
3. 去掉台面，取台面以上的点，按间隙 1.1 cm 连通成簇；
4. 每个簇：RANSAC 圆（Kasa 重拟合）拟合杯身壁，得到轴心、半径、高度；
5. 杯把方位：杯壁外 1.2 cm 以外点最密的 30° 方位窗；
6. 类别框架：+z 上，原点在杯底中心，高度和半径缩放到 1，+x 指向把手（`FrameCalibration`：半径比 0.99、高度比 1.0、原点 −0.002 m，开发帧上定）；
7. 把 S4-1 的类别 map（`category_map.carry`，和给整个实例打标签是同一个函数）贴到观测点上，机器人环形窗口，只在把手区（类别系 x > 1.05、|y| < 0.6）取峰，写 `interaction_record/v1`，来源 `pred:category_reg`；
8. B-geo 在所有拟合得上的簇里按（内点比例、rms、有没有把手）打分取最好的一个；把手区观测点 < 5 个，不猜，状态 `handle_not_visible`。

三档：
- **B-geo（主档）：** 只读 `s5_bench.load_inputs` 给的两张深度图和 K、T。不读实例名、位姿、分割、真值记录。
- **B-oracle：** 用分割 mask 给出的目标点做同样的配准，配准本身的上界；这是唯一读 `target_mask` 的模式。
- **B-vlm（可选，GPU）：** **没有做。** 先看 B-geo 够不够线，已经过线，且 B-oracle 说明“找目标”不是限制，所以没花 GPU。

开发规矩：参数只在开发帧（序号 60–99，另一套种子，`frames_dev`）上定，基准帧（0–59）没有用来调参。开发帧上的数字不是基准的数字（开发帧：M_seen 0.75，M_tall_thin 0.825，各 40 帧）；基准帧上 M_tall_thin 是 68.3 %（Wilson 95 % 区间 [55.8, 78.7]），开发帧的 0.825 在区间上方；开发帧是调参用的，偏乐观（推断）。

## 4 预先登记和时间线

按 issue 的要求，打分代码、阈值、选页规则、默认参数在第一次在 M_tall_thin 上打分之前提交并推上去。

| 时间（UTC，12-10） | 事件 |
| --- | --- |
| 16:38 | `aa026a8`：基准（导出、清单、打分、往返、`s5_score.yaml`） |
| 17:05:59 | `569fe9b`：路线 B 的代码、`s5_register.yaml` 默认参数、`s5_review.py`（选页规则）= 登记 |
| 约 17:08–17:10（服务器钟） | B-geo、B-oracle、往返档在基准帧上跑完（`bench_cpu` 脚本，日志在 `$W/logs/affo71/`） |
| 约 17:12 | 第一次在基准上打 CPU 档分（预览，只有终端输出；写文件的那一次因 D_seen 没有 B 的预测而中断） |
| 17:13:47–17:17:22 | 预测文件的 NAS 时间戳（B-geo 17:13:47，往返 17:13:49，S3-2 头 17:17:22） |
| 17:18:06 | `scores/scores.json` 的 NAS 时间戳 |

NAS 的钟比服务器的钟快约 5 分钟（S3-2 头的队列作业 01:12 结束，文件时间 01:17），所以文件时间戳比真实时间晚；不管哪个钟，预测和打分都在登记提交之后。

注意：`aa026a8` 里的 `s5_score.yaml` 有一个 YAML 解析错误（`no_record` 的值里有未加引号的冒号），在 `569fe9b` 里修好并加了测试；改的只是引号，没有改任何阈值。第一版导出（没有真值框架字段）整个目录改名保留，不是结果：`s5_bench_v1_first_pass_no_frame_fields`。

## 5 验收对照

| # | 项 | 结果 |
| --- | --- | --- |
| 1 | 基准单独提交并推送，清单哈希可复核 | **通过**：`aa026a8`；`s5_bench_manifest.py --verify` → `hashes match` |
| 2 | B-geo 不读模拟器实例信息，用脚本或测试证明 | **通过**：`scripts/affordance/s5_check_blind.py`（把帧文件剥成只剩输入再预测，逐字节比较）：120 帧，0 个不同（输出 `$W/runs/rc365_category/s5_2_reg_v1/blind_check.txt`）；`tests/affordance/test_category_register.py` 里还有静态检查：B-geo 代码不出现 `NOT_INPUTS` 里的任何键 |
| 3 | 登记提交早于第一次 M_tall_thin 打分（以输出文件时间戳） | **通过**：登记 17:05:59Z；预测文件的 NAS 时间 17:13–17:17Z，打分文件 17:18:06Z（NAS 的钟快约 5 分钟，真实时间更早，仍在登记之后；见 §4） |
| 4 | 第 5 节的数字能用纯 Python 脚本重算，含配对差和区间 | **通过**：`s5_bench_score.py` 重算到 `scores_recheck/`，与 `scores/scores.json` 逐项相等（`a == b` 为真） |
| 5 | 可视化过标准 v1 第 5 节自检，媒体 ≤ 20 MB，含失败页 | **通过，有两点保留**：见 §7；媒体 9.1 MB |
| 6 | GPU 只在 AFFO-70 done 之后，总量 ≤ 0.2 h | **通过**：一个队列作业，卡 2，约 1 分钟 = 0.017 h（`run_record.json`）；B-vlm 没跑 |
| 7 | 测试通过，ruff 干净，文件 ≤ 500 行，S3-2 链和封装文件没动 | **通过**：全仓 `pytest` 944 passed，3 skipped；我的文件 `ruff check` / `ruff format` 干净；最长 385 行；S3-2 链文件没动 |
| 8 | 记录、EXPERIMENTS 第 28 节、README 条目 40 在分支上 | **通过**：本文件、`EXPERIMENTS.md` 第 28 节、`docs/vla/README.md` 第 40 条 |
| — | 过线（VLA Lead）：M_tall_thin 主档命中 ≥ 50 % 且错目标 ≤ 10 % | **过线**：68.3 %，3.3 % |

## 6 失败类型（B-geo，不是命中的 35 帧）

类型判定顺序固定（`affordance_vla/viz/s5_failure.py`，在看结果前定）：没有答案 → 选错簇（拟合轴离真轴 > 4 cm）→ 拟合偏（> 1.5 cm）→ 把手方位偏（> 25°）→ 把手上读数偏。

| 类型 | M_seen | M_tall_thin |
| --- | --- | --- |
| 把手上读数偏（3–10 cm） | 15 | 17 |
| 把手看不见 | 1 | 1 |
| 没有簇配得上杯子 | 0 | 1 |
| 选错簇 / 拟合偏 / 把手方位偏 | 0 / 0 / 0 | 0 / 0 / 0 |

**事实：** 35 个不命中里 32 个是“配准对了，读出的点离真接触点 3–10 cm”；簇、拟合、把手方位在这些帧上都没有超出规则。
**推断：** 偏差来自实例：S4-1 的类别 map 是源杯子的抓取在类别系里的汇总，贴到某些杯子（缩略图里白底带深色图案的那一只反复出现，开发帧里是 `mug_16`、`mug_2`、`mug_14`、`mug_18`）时，这只杯子自己的抓取峰落在把手的另一处。开发帧上用真框架加把手伸出量对齐，只在观测点上读，也只到 0.80，说明观测到的把手只是一部分（也是推断）。
无答案的帧（事实）：`M_tall_thin_005` 和 `M_seen_005` 有两个簇、杯身拟合内点 100 %，但没有观测到把手（把手点 None），状态 `handle_not_visible`；`M_tall_thin_040` 一个候选簇都没有（`no_target`）。推断：`_040` 里杯子紧靠机械臂，簇不完整；缩略图里机械臂在杯子旁边。`_005` 的页面在精选里。

## 7 可视化交付（AFFO-49「可视化审核标准 v1」）

notebook：`report/experiments/2026-12-10_s5_2_category_reg.ipynb`（`scripts/report/build_s5_2_category_reg.py` 生成，已执行，无报错）；媒体 `report/media/s5_2_category_reg/`（9.1 MB）：汇总页、两格 B-geo 缩略页（各 60 帧）、D_seen 缩略页（S3-2 头）、12 张精选回合页（A–E）、`numbers.json`。
选页规则在 `affordance_vla/affordance/s5_review.py`，登记在 `569fe9b`（在看基准结果之前）：每格每个主档，种子顺序前 2 帧、前 2 个不命中帧、前 2 个和参照在命中与否上不一致的帧。B-geo 的参照是 S3-2 头，B-oracle 的参照是 B-geo，两档并集每帧一页。

| 项 | 状态 |
| --- | --- |
| 每页页眉、配色按第 1 节；缺的面板写“无数据：原因” | 是：页眉有帧 id、任务、格子、种子、指令、提交、基准提交、帧哈希、选页原因；无簇或把手看不见的页上 B、C 面板写原因 |
| 面板 A–E | 是：A 输入（两视角 RGB、深度），B 配准和贴上去的类别 map（图像里画拟合圆柱、三条类别轴 x y z，类别系里观测点和源点云），C 解码（类别系里的得分、解码值、峰参数），D 3D（观测点、拟合体、把手射线、真值绿、B-geo 红，B-oracle 和 S3-2 头的点），E 记录表（模拟器/类别填的字段黄底） |
| 全帧缩略页覆盖所有帧，规则写在开头 | 是：120 帧 + D_seen 60 帧 |
| 精选页含失败 | 是：含把手看不见、没有簇、读数偏 3–10 cm 的页；每格 B-geo 一定有失败页 |
| 汇总页：两格 × 各档的命中率和三类计数，和 S3-2 头的配对差 | 是 |
| notebook 由 `build_*.py` 生成并执行，媒体在 `report/media/` | 是 |
| 关键图贴到 issue 上 | 交付评论附汇总页和 3–4 张精选页 |

保留：（1）B-vlm 没有做，所以没有 B-vlm 的页面；（2）S3-2 头和往返档没有各自的选页，它们出现在 B-geo 页的 D 面板（点）和 E 面板（表）里；往返档只出现在汇总页和缩略页之外的数字里。

## 8 复现和输出位置

```bash
source envs/server/project_env.sh; export PYTHONPATH=$PWD W=/mnt/nas/xinyizheng/affordance_vla
R=$W/runs/rc365_category/s5_bench_v1; O=$W/runs/rc365_category/s5_2_reg_v1
python scripts/affordance/s5_bench_manifest.py --verify
python scripts/affordance/s5_2_register.py --mode b_geo    --root $R --frames frames --out $O/preds/b_geo
python scripts/affordance/s5_2_register.py --mode b_oracle --root $R --frames frames --out $O/preds/b_oracle
python scripts/affordance/s5_bench_roundtrip.py --root $R --frames frames --out $O/preds/roundtrip
python scripts/affordance/s5_check_blind.py --root $R --frames frames > $O/blind_check.txt
bash scripts/server/submit_queue_job.sh 164 s5_2_s32_head 16000 1 "cards=2 3 5 6 7" -- \
    bash $PWD/scripts/affordance/run_s5_bench_s32_head_gpu.sh --root $R --out $O/preds/s32
python scripts/affordance/s5_bench_score.py --root $R --cells M_seen M_tall_thin --reference s32 --out $O/scores \
    --method s32=$O/preds/s32 --method b_geo=$O/preds/b_geo --method b_oracle=$O/preds/b_oracle --method roundtrip=$O/preds/roundtrip
python scripts/affordance/s5_bench_score.py --root $R --cells D_seen --reference s32 --out $O/scores_d_seen \
    --method s32=$O/preds/s32 --method roundtrip=$O/preds/roundtrip
python scripts/affordance/s5_2_run_record.py --run $O --bench $R --registration-commit 569fe9b
python scripts/affordance/s5_2_figures.py --run $O --bench $R --media report/media/s5_2_category_reg
python scripts/report/build_s5_2_category_reg.py
```

输出（NAS，不进 git）：`$W/runs/rc365_category/s5_bench_v1/`（`frames/` 180 帧、`frames_dev/` 80 帧、`truth/`、`truth_dev/`、`manifest.json`）；`$W/runs/rc365_category/s5_2_reg_v1/`（`preds/{b_geo,b_oracle,roundtrip,s32}`、`scores/`、`scores_d_seen/`、`scores_recheck/`、`blind_check.txt`、`run_record.json`）；开发帧结果 `s5_2_dev/`；日志 `$W/logs/affo71/`。

## 9 没做和没验证的

- B-vlm（Qwen3-VL-4B 框）没做。
- 路线 B 只在杯子上做，抽屉把手没有 B 档；D_seen 只有 S3-2 头和往返的数字。
- 每格 60 帧，区间宽（命中率的 95 % 区间约 ±12 点）；M_seen 和 M_tall_thin 的 5 点差分不开。
- 全部是离线：没有接进闭环，也没有看 B 的记录接进 FiLM 之后的任务成功率（AFFO-73）。
- B 的单个参数（簇间隙 1.1 cm、把手窗 30°、外凸 1.2 cm 等）只在开发帧上定了一次；没有做敏感性扫描之外的消融（簇间隙扫描在开发帧上：0.010–0.012 都是 80/80 孤立，0.009 是 76/80）。
- S3-2 头在这批帧上很差（M_seen 1/60），和 AFFO-65 看到的“只有 7/43 在 3 cm 内”一致；没有拿它的训练帧复算过，这一点没有再核对。

## 10 验收（VLA Lead，2026-12-10，第 1 轮，`0aceb1b`）

复算的脚本和输出在 `$W/runs/rc365_category/affo71_accept/`（`recompute71.py`、`recompute71.json`）。

- **数字：** 我用自己的纯 Python 脚本（不 import 项目代码，bootstrap 用另一个种子），从预测文件和真值文件复算。三分类计数、命中率、误差中位数、配对差和区间都和第 1 节一致：
  - `M_tall_thin` 上 B-geo 是 41 / 17 / 2，命中 68.3 %，选错目标 3.3 %，过线；
  - 对 S3-2 头 +68.3 点 [+56.7, +80.0]。
- **方向：** `M_tall_thin` 上 B-geo 的闭合线误差中位数 9.6°，接近方向 10.1°；S3-2 头是 69.2° 和 40.2°。
- **基准：** `aa026a8` 单独推送；`manifest.json` 的哈希复核一致。AFFO-72 的 worktree 从这个 commit 起。
- **不读模拟器实例信息：**
  - 读了代码：B-geo 只用 `load_inputs` 里的深度、K、T；帧名只作为元数据写进记录；
  - 盲检 120 帧，结果逐字节相同。
- **事先登记：**
  - `569fe9b` 的时间是 17:05:59 UTC；
  - 基准帧上最早的预测约 17:08 UTC，最早的打分 17:12 UTC（NAS 时钟按快 5.5 分钟校正过）；
  - 在这之前，没有路线 B 在基准帧上的输出：`s5_2_dev` 用的是序号 60–99 的帧。
- **GPU：** 一个作业 `164_s5_2_s32_head`，卡 2，17:11–17:12 UTC，在 AFFO-70 批准（16:27 UTC）之后，约 0.017 小时。
- **代码：** pytest 944 passed、3 skipped；ruff 干净；新文件最长 429 行；除 `EXPERIMENTS.md` 和 README 外都是新文件，没动 S3-2 链路和评测包装。
- **可视化：** notebook 执行过，没有报错；选页规则写在开头；媒体 9.1 MB；有失败页（读数偏、把手看不见）。
  - B-vlm 没做，S3-2 头和往返没有单独的选页，作为参照可以接受。
- **对照的读法：** S3-2 头在它自己的闭环里，CoffeeSetupMug 的 10 个回合也是 0 命中（中位 8.4 cm），所以这里的 0/60 说明的是这个头本身，不是基准有问题。
  - 它是用逐示范标签训的。同等条件的 2D 对照，是 AFFO-66 用类别级标签训的头，在 S5-4 补上。
- **偏的 32 帧，读数落在哪里：** 用 `offset_geom71.py` 复算，结果在 `offset_geom71.json`。高度按拟合的桌面和杯高归一；误差 3.1–5.8 cm。
  - `M_seen` 15 帧：方向对，和真值绕杯身只差 5°（中位数，下同）；高度不对，真值在杯高的 0.72 处，B-geo 读在 0.27，低了 4.3 cm。
  - `M_tall_thin` 17 帧：
    - 真值高度和命中帧一样，都是 0.26；B-geo 读得偏高，0.38，命中帧是 0.33。
    - 主要差在绕杯身的位置：差 50°，水平差 3.3 cm。例子是 `M_tall_thin_002`，差 52°。
    - 把手方向本身都在真方向的 25° 以内（第 6 节的规则）。
  - 两格偏的方式不一样，但都符合第 6 节的推断：“这只杯子自己的抓取峰落在把手另一处”。
  - 瘦高杯上，绕开约 50° 的真值点还在不在把手上，我没有查。这关系到基准真值本身，AFFO-72 验收时一起看。

**结论：通过。** 只把文档（记录、notebook、构建脚本、媒体、`EXPERIMENTS.md` 第 28 节、README 第 40 条）合进 `main`，代码留在 `agent/vla-engineer/affo-71`，跟着 AFFO-20。

