"""Opening and closing sections of the review of 7 - 13 Dec 2026: the one-page overview (section 0) and what is pending.

Written by VLA Lead on 11 Dec 2026 (interim version, first sent in chat and then committed at the project lead's request). The
numbers are those of the accepted records and of the comments on AFFO-49 up to 11 Dec 2026, 10:47 UTC; nothing is computed here.
The weekly assembly of 13 Dec (AFFO-22) updates these cells in place. The text is Chinese.
"""


def intro_cells(md) -> None:
    md(r"""
# 本周周报（12-07 – 12-13）：affordance map 从模块到类别泛化主实验

**当前是 12-11 的中间版。** 12-13 的周报汇总（AFFO-22）会在同一份 notebook 上更新：同一周内，新内容覆盖旧内容。

- **第 1 节：交互式 3D。** 直接用 R0、R2 审核包里存下的深度、相机和轨迹画，可以拖动、缩放、悬停看数值。需要在 JupyterLab 或 VS Code 里打开 notebook。
- **第 2–12 节：** 复用各任务验收时交上来的周报小节（`scripts/report/weekly_2026_12_07_*.py`）。
- **第 13 节：** S5-2 路线 B。
- 本 notebook 不算任何新数字。图里的标注是英文，正文是中文。

**重新生成**（在 repo 根目录，Mac，大约 20 秒）：

```bash
export PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH
python scripts/report/build_weekly_2026_12_07.py report/2026-12-07_weekly_review.ipynb
python -m nbconvert --to notebook --execute --inplace report/2026-12-07_weekly_review.ipynb
```
""")


def overview_cells(md) -> None:
    md(r"""
## 0 · 一页总览

**研究主张**（AFFO-61，12-09 批）：用类别级、可解释的 3D 交互真值，让"一类物体 × 一种动作"泛化到同类的新实例，而且要在底座会掉分的条件上证明。测试平台是 M：杯子 × 抓把手（`CoffeeSetupMug`）。

| 阶段 | 任务 | 一句话结果（事实） | 节 |
|---|---|---|---|
| 1 | S1-1 affordance 模块 | 真值 map 存成 16 px 格 + 偏移 + 3D 层 + 深度，解码回来误差中位数约 0.6 cm，87 % 在 3 cm 内：格子格式本身不丢精度 | 2 |
| 1 | S1-2 接口诊断 | 现有接口上，计划对动作的影响很弱 | 3 |
| 2 | S2-1 map 头 | 冻结 VLM 特征上，16 × 16 稠密头最好，3 cm 命中 16.0 %，误差中位数 4.9 cm；给真深度是 46.9 % | 4 |
| 2 | S2-2 注入方式 | 选 FiLM（路线 F） | 5 |
| 3 | S3-1 3D 内容消融 | FiLM 只用上了计划里的**位置**，方向类字段没被用上 | 7 |
| 3 | S3-2 端到端、R0 | 残差深度头 3 cm 命中 17.3 %；闭环 17/80，真计划是 40/80；R0 里损失出在 map 选接触点 | 8、9 |
| 4 | S4-0 难测试集 | M 瘦高杯让底座掉分：17/60 对见过的 34/60，配对差 +28.3 [+15.0, +41.7]；D（抽屉）没过关口 | 10 |
| 4 | S4-1 类别级标签 | 杯子类别 map 迁移通过（着陆率 0.944），抽屉不通过（0.345）；生成了配对反事实 | 11 |
| 5 | S5-1 主实验 | 三条事先登记的线都没过：瘦高格 K-GT − C0 = +1.7 [−6.7, +10.0] | 12 |
| 5 | S5-2 路线 B（类别 map 配准） | 离线过线：瘦高格 3 cm 命中 41/60，选错 2/60；比 S3-2 头高 +68.3 [+56.7, +80.0] | 1.3、13 |
| 5 | S5-3 路线 A（点云头） | GPU 超额，blocked，等项目负责人选 1A / 1B / 1C | 14 |

**阶段 5 的主结论**（AFFO-49，12-11，R2 已通过）：
- 类别级真值计划**把手送到了对的地方**：瘦高格第一次接触离真接触点 ≤ 5 cm 的回合，C0 是 36/60，K-GT 是 56/60。
- 但**碰到之后失败**：这 56 个里只成功 7 个。
- 【推断】策略用了计划的位置，没用上方向：接近方向误差还有 52°。这和 S3-1 的发现一致。
- 另外，学出来的 2D map（K-Pred）选错目标 33/60，map 本身也是瓶颈。这正是 12-10 方向修改要解决的：路线 A、路线 B。
""")


def pending_cells(md) -> None:
    md(r"""
## 14 · 现在在等什么（12-11）

| 事项 | 状态 | 谁 |
|---|---|---|
| **AFFO-72（S5-3 路线 A，点云头）** | blocked：GPU 已用 1.15 小时，其中 0.77 小时被一个 bug 白用了，bug 已修（`db60269`）。等项目负责人选 **1A**（上限 2.1 小时，主模型 + 两个消融，VLA Lead 推荐）/ **1B**（1.9 小时）/ **1C**（停） | 项目负责人 |
| AFFO-73（S5-4，新 map 头接进 K-GT 跑闭环） | backlog：等 AFFO-72 验收。路线 B 已经过线，会进闭环 | 自动 |
| AFFO-68（审批 6，阶段 5 收尾） | backlog：等 AFFO-73 完成 | 之后交给项目负责人 |
| 待查：瘦高杯的类别真值点是否在把手上 | 在 AFFO-72 验收时一起查 | VLA Lead |
| 本周周报汇总 | 12-13，AFFO-22，在本 notebook 上更新 | 自动 |
""")
