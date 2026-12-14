# 类别泛化 S5-4：新 map 头进闭环（K-Pred-Reg，路线 B）

AFFO-73（AFFO-49 阶段 5 的 S5-4），VLA Engineer，2026-12-14。分支 `agent/vla-engineer/affo-73`（从 `main` 起，合入了 AFFO-66 的 `9524c49` 和 AFFO-71 的 `0aceb1b`；合并冲突只在文档，文档按 `main` 的版本保留）。命令登记在 `EXPERIMENTS.md` 第 30 节（第 29 节留给 AFFO-72，没合进这条分支）。
预注册提交 `52ae6d2`（2026-12-11 20:48:30 服务器本地时间，统计规则、选样规则、评测配置、记录来源开关），早于第一个评测作业（试跑 20:49，正式 21:01）。
本记录**不写主结论**：主结论等 R2 和审批 6。下面只列做了什么、数是多少、过线与否、没做到或没验证的事。

**范围（VLA Lead 放行评论，12-11）：** 只跑路线 B 的一组 **K-Pred-Reg**（S5-2 的 B-geo，`pred:category_reg`）。路线 A（点云头）没过离线线，**没有进闭环**；K-Pred-PC 没跑，AFFO-72 的分支没合。

## 1 做了什么

- **开关：** `scripts/affordance/s5_4_predict_plans.py --record-source {head_2d, category_reg}`。默认 `head_2d` 把参数原样交给 AFFO-66 的 `s5_1_predict_plans.py`，行为不变（有测试）。`category_reg` 在 CPU 上用 B-geo 读 AFFO-66 的 K-Pred 的 120 个回合开头画面，写 120 个计划文件（`record.source = pred:category_reg`）。开关只接受 `category_reg` 这一个新值。
- **接线自检（放行评论要求）：** 120 个回合开头画面的像素哈希（`frame_sha`）都和 S5-2 基准里的画面相同；B-geo 在这些画面上的记录和 `s5_2_reg_v1/preds/b_geo/` 逐项一致（点的最大差 0，状态不同的 0 个）。计划文件的命中分布 `M_tall_thin` 41 / 17 / 2（命中 / 偏 3–10 cm / 无答案），`M_seen` 44 / 15 / 1，和 S5-2 的 41 / 17 / 2 相同。
- **评测：** `configs/rc365/s5_4/eval.yaml` 继承 `../s5_1/eval.yaml`，只加一组 `K-Pred-Reg`（K-GT 的检查点 `s5_1_K_GT_merged_4000`，不另训，`record_source: category_reg`，格 `M_seen`、`M_tall_thin`）。`s5_1/eval.yaml` 解析后的 sha256 和合并前相同（测试里钉住）。C0、I-GT、K-GT、K-Pred 没有重跑，直接用 AFFO-66 的 `episodes.jsonl`，按同一批种子配对（基础种子 4000，每格 60 个回合）。`kind`、`motion`、`turn` 和计划终点的规则同 K-Pred（由仿真器补，不算 map 的功劳）。
- **统计：** `affordance_vla/analysis/s5_4_stats.py` 把 AFFO-66 预注册的 `s5_1_stats` 规则用到新组上（K-Pred-Reg 当作 K-Pred 读，去掉 2D 头的行），自助法同样（配对，重采样 10000 次，种子 20261210）。`scripts/rc365/s5_4_recompute.py` 用纯标准库另算一遍：**82 个值对照 `summary.json`，0 处不同。**
- **共用评测代码的改动：** `scripts/rc365/s5_1_client.py`（组表加 `K-Pred-Reg`，预测组用 `PREDICTED`）、`s5_1_replay_groups.py`、`affordance_vla/viz/r2_{panels,data,page}.py`（组列表可传，默认不变）。验证：上面的配置 sha256、客户端组表和喂入方式的测试、全套 pytest；**没有**对 AFFO-66 的页面做逐字节前后对比。
- **GPU：** 队列作业 2 个，都在卡 1，每次一个闭环作业，`clients=12`：试跑 4 个回合 0.183 h（20:49–21:00），正式 `K-Pred-Reg` 两格 120 个回合 0.85 h（21:01–21:52，exit 0）。合计 **1.033 h**，上限 2.5 h。

## 2 结果（每格 60 个配对回合，`eval/K-Pred-Reg/episodes.jsonl`；其余组是 AFFO-66 的）

成功数：

| 组 | M_seen | M_tall_thin |
| --- | --- | --- |
| C0 | 22/60 | 6/60 |
| I-GT | 13/60 | 9/60 |
| K-GT | 18/60 | 7/60 |
| K-Pred（2D 头） | 7/60 | 3/60 |
| **K-Pred-Reg（路线 B）** | **18/60** | **9/60** |

配对差（点，自助法 95 % 区间）：

| 格 | 对比 | 差 | 区间 |
| --- | --- | --- | --- |
| M_tall_thin | K-Pred-Reg − C0 | +5.0 | [−5.0, +15.0] |
| M_tall_thin | K-Pred-Reg − K-GT | +3.3 | [−5.0, +13.3] |
| M_tall_thin | K-Pred-Reg − K-Pred | +10.0 | [+1.7, +20.0] |
| M_tall_thin | K-GT − C0 | +1.7 | [−6.7, +10.0] |
| M_seen | K-Pred-Reg − C0 | −6.7 | [−21.7, +8.3] |
| M_seen | K-Pred-Reg − K-GT | +0.0 | [−13.3, +13.3] |
| M_seen | K-Pred-Reg − K-Pred | +18.3 | [+8.3, +30.0] |

**保住的增益** (K-Pred-x − C0) / (K-GT − C0)，`M_tall_thin`：2D 头（AFFO-66）**−3.00 [−6.0, +1.0]**；路线 B **3.00 [−0.5, 7.0]**（线：≥ 0.5，AFFO-61）。形式上路线 B 过 0.5，但分子 +5.0 点、分母 +1.7 点，分母很小：只有 57 % 的重采样里 K-GT − C0 > 0，所以这个比值**没有统计意义**，区间跨过 0。`M_seen` 上 K-GT − C0 = −6.7 ≤ 0，比值对两个头都没有定义（14 % 的重采样里分母 > 0）。

起点选点（记录里的接触点离真值把手点：≤ 3 cm 命中 / 3–10 cm 位置偏 / > 10 cm 错目标 / 无答案）：

| 组 | 格 | 命中 | 位置偏 | 错目标 | 无答案 |
| --- | --- | --- | --- | --- | --- |
| K-Pred | M_seen | 4 | 23 | 33 | 0 |
| K-Pred | M_tall_thin | 4 | 23 | 33 | 0 |
| K-Pred-Reg | M_seen | 44 | 15 | 0 | 1 |
| K-Pred-Reg | M_tall_thin | 41 | 17 | 0 | 2 |

中位数误差（接触点 cm，方向度）：

| 组 | 格 | 记录接触点 | 第一次事件处夹爪 | 接近方向 | ≤ 20° | 闭合线 | ≤ 20° |
| --- | --- | --- | --- | --- | --- | --- | --- |
| K-Pred-Reg | M_seen | 1.2 | 2.5 | 94.1 | 3 % | 17.3 | 68 % |
| K-Pred-Reg | M_tall_thin | 2.0 | 3.2 | 51.9 | 3 % | 23.4 | 44 % |
| K-GT | M_seen | 0.1 | 2.2 | 84.5 | 12 % | 16.8 | 63 % |
| K-GT | M_tall_thin | 0.1 | 2.5 | 51.9 | 8 % | 21.2 | 48 % |
| K-Pred | M_seen | 41.1 | 3.9 | 134.1 | 0 % | 29.1 | 32 % |
| K-Pred | M_tall_thin | 12.5 | 5.1 | 105.2 | 0 % | 26.1 | 41 % |

失败归因（标准 §2 G，每个回合只归一类）：

| 组 | 格 | 记录错 | 记录对没跟上 | 跟了但接触后失败 | 成功 |
| --- | --- | --- | --- | --- | --- |
| K-Pred | M_tall_thin | 56 | 0 | 3 | 1 |
| K-Pred-Reg | M_tall_thin | 19 | 4 | 31 | 6 |
| K-Pred | M_seen | 56 | 1 | 1 | 2 |
| K-Pred-Reg | M_seen | 16 | 3 | 28 | 13 |

`frame_match`（读 map 的画面和执行时的画面一致）不一致的回合：0 个。

**事实：** 记录对了（≤ 3 cm）的回合数从 2D 头的 4 个升到 41–44 个；闭环成功数 `M_tall_thin` 9 vs 3，`M_seen` 18 vs 7（和 K-GT 一样）。**事实：** 路线 B 的接近方向中位误差和 K-GT 相近（`M_tall_thin` 都是 51.9°，`M_seen` 94.1° 对 84.5°；路线 B 在 ≤ 20° 的只有 3 %），记录对了的回合里仍有 31 / 28 个跟了但接触后失败。**推断：** 记录对了以后，限制在接触之后和接近方向上，和 AFFO-66 里 K-GT 自己的情形一致；没有单独验证。

## 3 一个例子和「真值点在不在把手上」

例子：`M_tall_thin` 序号 11（种子 270172893）：C0 失败，K-GT 成功，K-Pred 记录选错（10.7 cm），K-Pred-Reg 记录选对（1.0 cm）但失败。选法：规则（每格前 2 个 + 组间结果不一致的回合，规则在看结果前就定了）选出 [0, 1, 11, 15]；用哪个**是我看了结果之后挑的**，因为四组结果各不相同，不代表典型。K-GT 和 K-Pred-Reg 前半程几乎重合（最近 1.7 / 2.2 cm，夹爪第 117 / 109 步合上）；K-GT 在第 340 步重新张开、第 375 步成功，K-Pred-Reg 到第 562 步才张开，跑满 600 步失败。图和视频在 notebook 里。

**VLA Lead 要的一句话：** `M_tall_thin` 上路线 B 的读点和真值点绕杯身差约 50° 时，真值点**不在把手上，在杯身上**（`scripts/rc365/s5_4_handle_check.py`，结果 `handle_check.json`）：读点离真值 3–10 cm 的 17 个回合里，绕杯身差的中位数是 50°；其中差 ≥ 30° 的有 12 个（41°–62°）。这 12 个的真值点只在拟合杯身圆外 0.1–0.5 cm（中位数 0.4 cm），离路线 B 认出的把手点 1.9–3.2 cm（中位数 2.5 cm）；41 个命中回合里，真值点在圆外中位数 1.2 cm（0.3–2.4 cm），离把手点中位数 0.3 cm（最大 0.9 cm）；其余 5 个（差 < 30°）真值点离把手点 0.2–0.4 cm，在把手上。58 个有记录的回合里，真值点离观察到的表面最远 0.9 cm，所以它在杯子上，只是在这 12 个回合里不在把手那一侧。**推断：** 真值是 S4-1 的类别级标注按实例的位姿搬过来的；这 12 个杯子的把手方位和类别标注不一致，所以真值落在杯身壁上，而路线 B 的读点在观察到的把手上。这说明 AFFO-71 在这些回合上的「偏 3–10 cm」有一部分是真值点自己的问题；这一点需要在 AFFO-72 验收时核对，我没有改真值，也没有重算路线 B 的命中率。

## 4 没做到或没验证的事

- K-Pred-PC 没跑，路线 A 没进闭环；`D_seen` 没跑（范围是 M 的两格）。
- 保住的增益的分母太小（+1.7 点，区间跨 0），比值 3.00 不能当作证据；`M_tall_thin` 上 K-Pred-Reg 比 K-GT 高 3.3 点 [−5.0, +13.3]，也没有显著差别。
- 没有做 AFFO-66 页面的逐字节前后对比（见 §1）。
- 一个回合起点读到的记录是固定的：计划在回合开头读一次，`kind`、`motion`、`turn` 来自仿真器，和 AFFO-66 的 K-Pred 一样；没有改这条规则。
- 运行记录写在 `$W/runs/rc365_category/s5_4_v1/run_record.json`（issue 写的是 `s5_4_kpred_v1`，我另建了同名目录链接指向 `s5_4_v1`）。

## 5 复现

```bash
# 在服务器、仓库根目录；W=/mnt/nas/xinyizheng/affordance_vla
python scripts/affordance/s5_4_predict_plans.py --record-source category_reg          # CPU，秒级，写 120 个计划文件
bash scripts/server/submit_queue_job.sh 164 s5_4_eval_K-Pred-Reg 40000 1 "cards=0 1 2 3" -- \
    env GROUP=K-Pred-Reg bash $PWD/scripts/rc365/run_s5_4_eval_gpu.sh                  # GPU，只通过队列，不要直接跑
python scripts/rc365/s5_4_report.py                                                    # summary.json + table.md
python scripts/rc365/s5_4_recompute.py                                                 # 纯标准库复算
python scripts/rc365/s5_4_handle_check.py                                              # 真值点是否在把手上
python scripts/report/s5_4_make_bundle.py --out $W/runs/rc365_category/s5_4_v1/r2_bundle_v11
python scripts/rc365/s5_4_run_record.py --commit <sha> --prereg-commit 52ae6d2
# Mac（env affordance-vla-sim）：python scripts/report/build_s5_4_review.py --commit <sha> --d-note "<一句话>"
```

输出只在 `$W/runs/rc365_category/s5_4_v1/`：`kpred_reg/`、`eval/K-Pred-Reg/`、`eval/{summary.json,table.md}`、`r2_bundle_v11/`、`videos/`、`handle_check.{json,npz}`、`run_record.json`。notebook `report/experiments/2026-12-14_s5_4_kpred_routes.ipynb`，媒体 `report/media/s5_4_kpred_routes/`（33 MB）。

## 6 验收（VLA Lead，2026-12-14，第 1 轮，`be2c8a2`）

复算的脚本和输出在 `$W/runs/rc365_category/affo73_accept/`（`recompute73.py`、`recompute73.json`）。

- **数字：** 我用自己的纯 Python 脚本（由 AFFO-66 验收的脚本改来，不 import 项目代码），从五个组的 `episodes.jsonl` 复算。和第 2 节逐个一致：
  - 成功数（`M_seen` / `M_tall_thin`）：C0 22 / 6，I-GT 13 / 9，K-GT 18 / 7，K-Pred 7 / 3，K-Pred-Reg 18 / 9；
  - `M_tall_thin` 配对差：K-Pred-Reg − K-Pred +10.0 [+1.7, +20.0]，− C0 +5.0 [−5.0, +15.0]，− K-GT +3.3 [−5.0, +13.3]；
  - 保住的增益：K-Pred-Reg 3.00 [−0.5, 7.0]，2D 头 −3.00 [−6.0, +1.0]；分母 K-GT − C0 只有 +1.7 点，只有 57 % 的重采样为正，比值没有统计意义；`M_seen` 上无定义；
  - 起点选点：K-Pred-Reg `M_seen` 44 / 15 / 0 / 1，`M_tall_thin` 41 / 17 / 0 / 2；归因（`M_tall_thin`）19 / 4 / 31 / 6。
  - 五个组同一格同一序号的种子全部相同。
- **合并计划：** 两个合并提交是 12-11 20:39（UTC+8），合并计划评论是 20:41，早了两分钟；除合并外，没有在计划之前动手。"记录来源"开关默认 `head_2d`，S5-1 配置的 sha256 有测试钉住。
- **事先登记：** `52ae6d2` 是 20:48:30，第一个作业（试跑）20:49 开始。
- **GPU：** 按 `status.tsv`，卡 1 上两个作业：试跑 20:49–21:00，`K-Pred-Reg` 21:01–21:52，合计 1.03 小时（上限 2.5）。一次一个闭环作业，`clients=12`。
- **共享的评测代码：** `s5_1_client.py`、`s5_1_replay_groups.py` 只在已有的分派里加了新组名（我读了改动），已有组的路径不变。没有做页面的逐字节前后对比。
- **代码：** 服务器上 pytest 1037 passed、2 skipped；ruff 干净；源文件最长 495 行。
- **可视化：** 我打开了 `summary.png`、四张正文大图和 `handle.jpg`，每个子图都渲染出来了，全宽下文字读得清。正文例子（序号 11）来自规则选出的集合，但是看了结果后挑的，记录里写明了；它展示四种结局，不代表典型。
- **真值点在不在把手上：** 我从 `handle_check.json` 重数：`M_tall_thin` 上 17 个偏 3–10 cm 的读数里，12 个绕杯身差 40.7°–62.1°。这些帧里真值点只在拟合杯身圆外 0.07–0.49 cm，离最近的把手点 1.9–3.2 cm，所以**在杯身壁上，不在把手上**（事实）。
  - 【推断】类别标注按实例位姿搬到了把手方位不同的杯子上，所以基准真值高估了路线 B 在 `M_tall_thin` 上的误差（离线 41 / 17 / 2，本条的 19 个"记录错"）。真值没有改，也没有用改过的真值重算。
- **读法：** 路线 B 的计划让 K-GT 策略拿到和真值计划一样的成功数（见过 18 对 18，瘦高 9 对 7），在瘦高格比 2D 头高 +10.0 点 [+1.7, +20.0]，S5-1 里"预测 map 掉分"的问题没有了。保住增益这条线没法判，因为 K-GT 本身就没有高过 C0。回合仍多半在接触之后失败（瘦高 60 个里 31 个跟了计划但失败）。

**结论：通过。** 只把文档（记录、notebook、构建脚本和文字模块、媒体 33.2 MB、`EXPERIMENTS.md` 第 30 节、README 第 42 条、周报第 12 节）合进 `main`，代码留在 `agent/vla-engineer/affo-73`（`be2c8a2`），跟着 AFFO-20。
