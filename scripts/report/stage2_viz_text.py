"""The cells of the stage-2 visualisation notebook (AFFO-57): Chinese captions, English figure annotations.

`CELLS` is a list of ("md" | "code", text); `build_affordance_stage2_viz.py` turns it into the notebook. Every number in a caption
was read from the bundle (the check cell at the end prints them again) or from the S1-2 / S2-1 record docs it cites.
Facts and inferences are marked 事实 / 推断.
"""

SETUP = '''
import io, sys, json, time
from IPython.display import Image, display
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "affordance_vla").is_dir())
sys.path.insert(0, str(ROOT))
from affordance_vla.viz.bundle import Bundle
from affordance_vla.viz.figures import make

T0 = time.time()
b = Bundle(ROOT / "@BUNDLE@")          # the only data this notebook reads; no NAS, no GPU
size_mb = sum(f.stat().st_size for f in (ROOT / "@BUNDLE@").rglob("*") if f.is_file()) / 1e6
print(f"bundle: {len(b.frames)} samples, seeds {b.seeds}, {size_mb:.1f} MB, exported at commit {b.index['commit']}")

def show(name, dpi=100):
    """Draw one figure of the registry (affordance_vla/viz/figures.py) and show it as a PNG."""
    fig = make(name, b)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    display(Image(data=buf.getvalue()))
'''

CHECK = """
import numpy as np
from affordance_vla.viz.errors_fig import PANELS, split_rows
from affordance_vla.viz.selection import failure_type

rows = []
for name, kind in PANELS:
    s = split_rows(b.rows, kind)
    for head in ("regression", "grid", "dense"):
        g = s[s["head"] == head]
        e = np.where(np.isfinite(g["contact_m"].to_numpy(float)), g["contact_m"].to_numpy(float), np.inf)
        within = [(e[g["seed"].to_numpy() == sd] <= 0.03).mean() for sd in b.seeds]
        rows.append((name, head, int(len(g) / len(b.seeds)), f"{100 * np.mean(within):.1f} %", f"{100 * np.isfinite(e).mean():.0f} %"))
import pandas as pd
display(pd.DataFrame(rows, columns=["targets", "head", "n", "within 3 cm (mean of 3 seeds)", "decoded within 10 cm"]))
d = split_rows(b.rows, None)
d = d[d["head"] == "dense"]
print("dense head, failure types, share of all", len(d), "target decodes (3 seeds pooled):")
print(d.apply(lambda r: failure_type(r.to_dict()), axis=1).value_counts(normalize=True).round(3).to_string())
print(f"notebook ran in {time.time() - T0:.0f} s")
"""

CELLS = [
    (
        "md",
        """
# 阶段 2 训练了什么、学到了什么：图（AFFO-57）

**VLA 方向 · affordance 模块 S2（S2-1 三个 map 头；S2-2 的接口部分）· 只读数据包，不需要 NAS、GPU 和仿真器**

- **怎么读：** 图里的标注是英文，说明是中文。所有图用同一批真实数据：frame = `far30`（夹爪离示范接触点至少 30 cm 的最后一步），**没见过的厨房和实例**（`unseen_both`），第 1 个 seed。绿色 = 示范目标的真值，红 = 稠密头，黄 = 网格头，蓝 = 回归头。
- **样本不是挑好的：** 四个类型样本（抽屉把手、门把手、旋钮、物体）是每类按名字排序的第一个，**稠密头在这四个上都没有命中 3 cm**（事实，见 3 节）。命中的和未命中的各 4 个另放在 5 节的图库里。
- **事实 / 推断：** 说明里标「事实」的是从数据包或记录文档读出来的数；标「推断」的没有被实验证实。
- **在 Mac 上重跑：** 命令在最后一节；全程 CPU，约 1 分钟。
""",
    ),
    ("code", SETUP),
    (
        "md",
        """
## 1 · 训练内容总览

**这张图说什么：** 冻结的 Qwen3-VL-4B 给出特征，三个头（稠密 1.76 M、网格 2.06 M、回归 2.47 M 参数）是阶段 2 里**唯一训练的部分**，确定性的解码器（不学习）把图或记录变成 `interaction_record/v1`。（事实：参数量来自训练记录；缩略图是稠密头在一个抽屉样本上的真实输出。）
""",
    ),
    ("code", 'show("overview")'),
    (
        "md",
        """
## 2 · 监督信号：每个格子告诉损失什么

**这张图说什么：** 示范目标的格子监督全部字段；模板实例只监督分数和接触位置；模板水龙头和离相机不足 0.30 m 的接触被**整体排除**（紫）；没有模板的物体是 IGNORE（灰，既不是正例也不是负例）；其余是背景负例。（事实：规则在 `affordance_vla/affordance/heads/targets.py`；这个样本是数据包里唯一五类都出现的。）
""",
    ),
    ("code", 'show("supervision")'),
    (
        "md",
        """
## 3 · 逐层对比：真值、稠密头、网格头、回归头

**怎么读：** 每张图 4 行（真值，三个头）× 2 个视角（L、R）× 6 列（分数、投影到图上的 3D 闭合线、接近方向箭头、接触深度、置信度、指令分数）。线和箭头只画分数最高的 14 个格子。真值的「置信度」没有标签（训练时由接触是否在 3 cm 内推出），回归头没有图，所以最后一列是说明文字。
""",
    ),
    (
        "md",
        "**3a 抽屉把手**（`OpenDrawer`，seed 0）。事实：解码的接触点离真值：稠密头 5.1 cm、回归头 4.6 cm，网格头 10 cm 内没有候选；稠密头的分数图是弥散的（很多格子超过 0.3，所以线和箭头只画最高的 14 个），指令分数最高的格子在右下角真值所在的位置，指令选中的候选是靠近真值的那个，位置偏 5 cm。",
    ),
    ("code", 'show("layers_drawer_handle")'),
    (
        "md",
        "**3b 门把手**（`OpenCabinet`）。事实：稠密头 4.0 cm、网格头 4.3 cm，回归头 10 cm 内没有候选；三个头里没有 3 cm 内的。推断：门把手的真值只有 14 个格子，错一两个格子就超过 3 cm。",
    ),
    ("code", 'show("layers_door_handle")'),
    (
        "md",
        "**3c 旋钮**（`TurnOffStove`）。事实：稠密头 5.7 cm（其中沿视线的深度误差 4.3 cm，像素误差 3.8 px，类型是「深度错」），网格头 5.9 cm，**回归头 2.1 cm，命中 3 cm**。这是单个样本，不说明回归头在旋钮上更好。",
    ),
    ("code", 'show("layers_knob")'),
    (
        "md",
        "**3d 物体**（`PickPlaceCounterToCabinet`，胡萝卜）。事实：稠密头挑了另一个目标，离真值 9.0 cm（「挑错目标」）；网格头的候选离真值 3.3 cm（差 0.3 cm 没到 3 cm），回归头 10 cm 内没有候选。同一场景有多个目标，指令分数决定挑哪一个。",
    ),
    ("code", 'show("layers_object")'),
    (
        "md",
        """
## 4 · 3D 视图：基座坐标系下的点云、真值和各头的候选

**怎么读：** 点云是仿真深度用两个相机抬到机器人基座坐标系；绿色粗线加大点 = 真值接触、闭合线（线段）和接近方向（箭头）；其他颜色是三个头解码出的**所有**候选，点的大小 = 置信度。三个视角：斜、俯视、侧视。可旋转的网页版在 `report/media/weekly_2026_12_07/affordance_stage2_viz/scene3d_drawer_interactive.html`（5 MB，自带 plotly.js）。
""",
    ),
    (
        "md",
        "**4a 抽屉，近景（立方体 0.44 m）。** 事实：稠密头（红）和回归头（蓝）各有一个候选在真值附近（5.1 cm、4.6 cm），网格头 10 cm 内没有候选；线段（闭合线）和箭头（接近方向）的朝向可以和真值的对照。",
    ),
    ("code", 'show("scene_drawer_close")'),
    (
        "md",
        "**4b 抽屉，远景（立方体 1.0 m）。** 事实：标题里写了立方体外的候选个数（这个视角 7 个）；它们离真值远，是别的物体上的候选。",
    ),
    ("code", 'show("scene_drawer_wide")'),
    (
        "md",
        "**4c 物体，近景（胡萝卜）。** 事实：稠密头和网格头在真值周围各有 8 个候选（点大小 = 置信度），回归头的候选离真值更远，10 cm 内没有；指令分数选中的稠密候选是图 3d 里 9.0 cm 的那个。",
    ),
    ("code", 'show("scene_object_close")'),
    (
        "md",
        """
## 5 · 误差图

**5a 接触点误差的累计分布（CDF），按部件和物体类别分。** 事实：竖虚线是 1、2、3 cm。每条曲线终止在「在 10 cm 内得到候选的目标比例」，不是 100 %，因为候选只在 10 cm 内才和目标配对。稠密头 3 cm 内的比例：全部目标 16.0 %（网格 6.2 %，回归 1.2 %），物体 17.7 %，抽屉把手 7.8 %，门把手 7.4 %，旋钮 3.2 %，水龙头 3.6 %（只测没见过的厨房）。注意：抽屉、门把手、旋钮的样本数只有 17、27、31 个，3 个 seed 的差别大。
""",
    ),
    ("code", 'show("error_cdf")'),
    (
        "md",
        "**5b 物体类别的 3 cm 命中率。** 事实：只画样本最多的 10 个物体类别（每类 10 个目标）；稠密头在 9 个类别里不低于另两个头（eggplant 例外：网格 16.7 %，稠密 13.3 %），最高 mushroom 33 %，最低 ladle 3 %。每类只有 10 个目标，类别之间的差别不能当作显著。",
    ),
    ("code", 'show("error_categories")'),
    (
        "md",
        "**5c 失败类型的构成。** 事实：稠密头 1623 个目标解码（541 个目标 × 3 个 seed）里命中 16.0 %，深度错 26.1 %，没有候选（目标未被找到）23.5 %，位置偏 22.9 %，挑错目标 11.5 %。失败类型是从评估表推出的规则（在 `affordance_vla/viz/selection.py`），不是人工标注。",
    ),
    ("code", 'show("error_failures")'),
    (
        "md",
        "**5d 命中和未命中的图库。** 事实：上排 4 个稠密头命中（3 cm 内），下排 4 个未命中，标了失败类型和误差；绿 = 真值，红 = 指令选中的候选，黄 = 离真值最近的候选。未命中里有 3.5 cm（超过 3 cm 线 0.5 cm）也有 10 cm 内没有候选的。样本是固定随机种子从命中和未命中里抽的，不是挑好看的。",
    ),
    ("code", 'show("gallery")'),
    (
        "md",
        """
## 6 · 训练曲线：每个头、每一层、3 个 seed

**怎么读：** 实线 = 验证损失（99 帧），虚线 = 训练损失（654 帧，开着 dropout），每个 seed 一条线，灰竖线 = 每个 seed 保留的 epoch。数据来自已有的训练日志，没有重训。
""",
    ),
    ("code", 'show("curves")'),
    (
        "md",
        "事实：训练损失一直在降，接触点、闭合线、接近方向、深度的验证损失在 20–40 个 epoch 后基本不再降，保留的 epoch 是回归 22/14/31、网格 43/40/39、稠密 43/44/50（seed 0/1/2）；置信度的验证损失在前 10 个 epoch 内到最低点，之后一路上升（回归到 1.1，网格 0.8，稠密 0.87 左右），训练的置信度损失在 0.6 附近。只有 654 个训练帧。推断：过拟合是 3 cm 命中率低的原因之一，没有做消融。",
    ),
    ("md", "**指令投影（阶段 2 的 40 个 epoch）：** 只训练指令对格子的打分，验证损失如下。"),
    ("code", 'show("curves_selection")'),
    (
        "md",
        """
## 7 · S2-2：把记录交给策略的四条路，以及编辑计划后的动作变化

**S2-2（AFFO-55）的状态：** 写这张图时 AFFO-55 还没有交付输出，所以 7a 是四条注入路线的示意（来自代码），7b 用 S1-2 的 R2 输出画「编辑计划」的效果，标注为 **R2 (S1-2)**。画图代码只需要一个 Q7 格式的目录，AFFO-55 交付后按最后一节的方法加上。
""",
    ),
    (
        "md",
        "**7a 四条注入路线：** A 加（MLP(计划) 加到 16 个动作 token 上）、F FiLM、M 地图 token（交叉注意力）、D 把计划画在输入图像上。事实：A、F、M 作用在动作 token 的最后一层状态，D 改像素。",
    ),
    ("code", 'show("routes")'),
    (
        "md",
        "**7b 编辑效果（R2 (S1-2)：路线 A，训练时见过被挪动的计划）。** 事实：同一个快照，蓝 = 给示范计划时 16 步动作块的夹爪轨迹，红 = 给被编辑成另一个真实目标的计划，红虚线 = 编辑「应该」给出的轨迹，橙 = 随机方向的同等大小的编辑（对照）。标题里的 γ 是该快照上实现的变化比例。图里是数据包里的 6 个快照（每个任务一个），夹爪或编辑后的接触点不在某个视角的画面内时，在那个视角的图上写明（OpenDrawer 的左视角、TurnOffStove 的右视角）。快照来自训练集（S1-2 的限制）。",
    ),
    ("code", 'show("edit_effect")'),
    (
        "md",
        "**7c 全部 93 个快照的汇总（S1-2，12000 步检查点，95 % 区间按回合重采样）。** 事实：R2 真编辑 γ = 0.56 [0.44, 0.67]，随机对照 0.51 [0.42, 0.59]，差只有 0.05；图像换成灰图后 0.37。推断：R2 的动作对「计划被编辑」有反应，但和随机方向的编辑相比差别很小，不能说它读懂了目标位置。R1/R2/R3 的含义：R1 路线 A，R2 路线 A + 训练时见过挪动的计划，R3 路线 D + 挪动的计划。",
    ),
    ("code", 'show("edit_gain")'),
    (
        "md",
        """
## 8 · 核对数字、限制、重跑方法
""",
    ),
    ("code", CHECK),
    (
        "md",
        """
**限制（事实）：**
- 四个类型样本都没有被稠密头命中，是按名字取的，不是按结果取的；命中的例子在图库里。
- 训练只有 654 帧，曲线里过拟合明显；水龙头只在没见过的厨房上测（只有一个实例）。
- 7b、7c 的快照来自 S1-2 的训练集，R2 的「真编辑 − 随机对照」γ 差只有 0.05。
- 相机的内外参在样本间不变（外参差 ≤ 2.5e-5），所以 S2-1 的相机用来把 Q7 的夹爪和动作块投影到 Q7 的图上（目视核对过）。
- 7a 是示意图，不是测量。

**在 Mac 上重跑（约 1 分钟，CPU）：**
```bash
PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH python scripts/report/build_affordance_stage2_viz.py
```

**重新导出数据包（服务器，CPU，约 10 分钟；只读 S2-1、S1-2 的输出）：**
```bash
# 服务器仓库根目录，分支 agent/vla-engineer/affo-57
source envs/server/project_env.sh; export W=/mnt/nas/xinyizheng/affordance_vla PYTHONPATH="$PWD:$PYTHONPATH"
python scripts/affordance/s2_viz_export_bundle.py --config configs/affordance/s2_viz.yaml
```

**加上 S2-2（AFFO-55 交付后）：** 数据包的 `q7/` 是 Q7 格式（快照图像、夹爪位置、动作块、各变体的预测）。把配置里的 `q7_run` 和 `q7_ckpt` 改成 S2-2 的目录和检查点再导出（`--set q7_run=... --set q7_ckpt=...`），7b、7c 两张图用 `run_label` 改标注后会画出 S2-2 的结果；R2 (S1-2) 的数据包不需要覆盖，换一个 `bundle` 目录即可（`--set bundle=...`，然后 `build_affordance_stage2_viz.py --bundle <目录>`）。
""",
    ),
]
