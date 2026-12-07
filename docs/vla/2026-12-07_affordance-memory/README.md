# 3D affordance memory 与 VLA demo 设计

[最新版融合流程图](figures/integrated-pipeline.svg) · [矢量 PDF](figures/integrated-pipeline.pdf) · [TikZ 源文件](figures/integrated-pipeline.tex)

[可复制的接手 prompt](demo-handoff-prompt.txt) · [表示与文献调研](3D_affordance_memory_review.md) · [组合泛化流程图](figures/compositional-pipeline.svg)

## 部署流程

以环形把手抽屉为例。B 从 RGB-D 定位部件，以相似部件的抓持经验和直线拉动类型为先验，在新目标上重新估计抓位、夹爪朝向、开度、滑轨和行程。交互球检查候选抓姿沿行程的局部余量。可行的抓姿和运动约束写入可编辑的部件级 3D 记录。A 使 VLA 响应该记录，C 在接触后继续跟踪接触和关节进度。D 比较读取同一记录的冻结 VLA 与独立规划器，并分别记录原始动作与实际执行的动作。

## 按失败补数据

在开发场景回放中定位首次失败阶段，再选择要补的抓持与运动组合。在同一初态和指令下编辑 3D 记录，重规划并验证两个可行的示范分支。更新策略后回到开发场景比较。最终留出的组合单独评估，并在相同预算下与均匀补数据比较。

阶段诊断与恢复示范参考 [Agentic Data Curation](https://xinyuezhu.com/agentic-data-curation/) 的 [论文 §3.3 和 §5.2](https://www.alphaxiv.org/pdf/2612.06252)。这里记录的是待验证的设计。
