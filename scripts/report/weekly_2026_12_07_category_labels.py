"""Section of the week-5 review (2026-12-07): category-level labels and paired counterfactuals (AFFO-63, S4-1 of AFFO-49).

Imported by the script that assembles the notebook, which provides `ROOT`, `Image` and `display`. The figures are copies of the
review pages of `report/media/s4_1_category/` (made by scripts/affordance/s4_1_review_figures.py on real runs; the full R1 pack is
report/experiments/2026-12-10_s4_1_category_review.ipynb). Figure annotations are English, the text is Chinese.
"""

MEDIA = "report/media/weekly_2026_12_07/category_labels"


def _show(code, name: str, width: int = 900) -> None:
    code(f'display(Image(filename=str(ROOT / "{MEDIA}/{name}.jpg"), width={width}))')


def category_labels_cells(md, code) -> None:
    md(r"""
## 10 · 类别级标签和类别级配对反事实（S4-1，AFFO-63）

**做了什么：** 杯子 × 抓把手（`category:mug_handle`）和抽屉 × 拉开（`category:drawer_handle`）的类别级标签，逐帧覆盖全部预训练演示（杯子 102 条、抽屉 102 条，每步都有标签，0 失败）；在没见过的实例上做迁移检验；用「以物体为中心的片段变换」（MimicGen 的做法，仓库内最小实现）生成配对反事实，模拟器里闭环执行，只留环境判定成功的：(b) 同一把手的另一个可行抓取位置；(a)（第二轮）同场景换成预训练划分里的另一个同类实例。
""")
    md(r"""
*迁移检验（AFFO-15 的线：着陆率 ≥ 0.8，闭合轴中位数 ≤ 20°；对齐方法不变，模型只用预训练实例）：杯子 5 个目标实例全部达标（合并着陆率 0.944、闭合轴 12.0°，503 次抓取）；抽屉不达标（合并着陆率 0.345，闭合轴 18.7°；7 个把手型号都未达线，其中 `CabinetHandle001` 两项都没过）。下图是一个杯子实例页：类别框架里的地图、搬到该实例上的标签、两个相机上的五层（标签行在上、该演示真值行在下）。*
""")
    _show(code, "instance_CoffeeSetupMug_mug_4", 1000)
    _show(code, "instance_OpenDrawer_CabinetHandle010", 1000)
    md(r"""
*配对反事实：左边是原始演示，右边是同一把手上的另一个抓取（四个关键帧，抓取器轨迹，两张 `interaction_record/v1` 逐字段对比，来源列）。保留样本都做过一次确定性回放（状态偏差 0）。*
""")
    _show(code, "cf_cf_CoffeeSetupMug_0000_shift_m_+0.015", 1000)
    _show(code, "cf_cfa_CoffeeSetupMug_0000_mug_14_as_placed", 1000)
    _show(code, "cf_cfa_OpenDrawer_0000_CabinetHandle032", 1000)
    _show(code, "cf_fail_cf_OpenDrawer_0007_slide_m_+0.060", 1000)
    md(r"""
*每类的生成成功率（环境判定成功并通过回放的样本 / 尝试）和全部保留样本的缩略图：*
""")
    _show(code, "generation_table", 700)
    code(f'display(Image(filename=str(ROOT / "{MEDIA}/thumbnails_kept.jpg"), width=1100))')
    md(r"""
*S4-0 新形状上的标签（没有演示，真值行写「无数据：没有示范」；每页下方是只由几何算出的数字）：*
""")
    _show(code, "scene_M_tall_thin", 1000)
    _show(code, "scene_D_CabinetHandle036", 1000)
    md(r"""
**数字（事实，来自 `summary.json`）：** (b) 杯子 104 / 320 = 0.325（沿把手移动 `shift_m` 83 / 160，环上换方位角 `azimuth_deg` 21 / 160）；抽屉 77 / 106 = 0.726（另有 54 个变体落在把手之外，没有尝试）；保留样本里改了指令的：杯子 39 / 104，抽屉 60 / 77。(a) 换同类另一个实例（第三轮重做；第二轮杯子 2 / 320、抽屉 76 / 160 是场景文件重建不一致造成的，已改名存放，不作结论）：杯子 127 / 320 = 0.397（`handle_aligned` 56 / 160，`as_placed` 71 / 160；改了指令的 7 / 127），抽屉 96 / 160 = 0.600（改了指令的 49 / 96）。(a) 的 223 个样本在新进程里重放 222 / 223 成功，194 / 223 状态逐位一致（杯子 98 / 127，抽屉 96 / 96；失败的 1 个是 `cfa_CoffeeSetupMug_0020_mug_3_as_placed`）。杯子同一个杯子换给自己的对照：40 条源演示，演示本身 34 / 40，换给自己 27–28 / 40（标签不变的子集 17 / 20 和 15 / 19），没有达到 0.8，原因和修复见文档 6.6。方位角变体成功率低是物理原因（抓取转到杯壁上，推断，未逐一核对）。

**在模拟器里重放一个反事实**（一条命令，CPU，输出原始 / 反事实并排视频）：
`source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD; "$RC365_PYTHON" scripts/affordance/s4_1_replay_counterfactual.py --config configs/affordance/s4_1_category.yaml --sample cf_CoffeeSetupMug_0000_shift_m_+0.015`

**限制：** 抽屉的着陆率指标按 AFFO-15 的定义不达标（推断：该指标评的是人手抓取位置，和杆状把手不匹配）；S4-0 新形状上的着陆率检验用的是按同样缩放变换的预训练演示，不是真实演示；第二轮给 S4-0 的新形状和 6 个没有演示的把手型号加了只看几何的数字：`CabinetHandle036` 是旋钮（点云没有长轴，闭合线与长轴的夹角无定义；第二轮写的「17–65°」作废），M `short_wide` 的把手点云也接近圆（奇异值比 1.21–1.49），同样无定义，`tall_thin` 的一个场景里标签不在把手上，抽屉的运动方向和滑轨夹角在全部 64 个场景里是 0.0°。
""")
