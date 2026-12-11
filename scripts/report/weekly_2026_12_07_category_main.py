"""Section of the week-5 review (2026-12-07): category generalisation, main experiment (AFFO-66, S5-1 of AFFO-49).

Imported by the script that assembles the notebook, which provides `ROOT`, `Image` and `display`. The figures are copies of the pages of
the R2 review pack (`report/experiments/2026-12-11_affordance_R2_review.ipynb`, made by scripts/report/build_r2_review.py from the
server's bundle); the summary page is `summary.png` of the same build. Figure annotations are English, the text is Chinese.
"""

MEDIA = "report/media/weekly_2026_12_07/category_main"


def _show(code, name: str, width: int = 1000) -> None:
    code(f'display(Image(filename=str(ROOT / "{MEDIA}/{name}"), width={width}))')


def category_main_cells(md, code) -> None:
    md(r"""
## 11 · 类别泛化主实验：四组闭环对照（S5-1，AFFO-66）

**做了什么：** 同一个 FiLM 路线 F、8 个任务、12000 步日程里的第 4000 步，四组：**C0**（无计划，AFFO-20 的 R0）、**I-GT**（S2-2 的 F，类别图移到测试实例上）、**K-GT**（用类别级标签加 S4-1 反事实 a、b 训练，测试给同样的计划）、**K-Pred**（K-GT 的策略，计划来自用类别标签重训的地图头）。S4-0 的种子，`M_seen` 和 `M_tall_thin` 各 60 个回合（四组都跑），`D_seen` 只跑 C0 和 K-GT。共 600 个回合，每个回合都录了状态、动作块、相机和真接触点。
""")
    md(r"""
*总览：成功率（柱，竖线是 Wilson 区间，只用于画图）、每个回合归到恰好一类的失败归因、接触和方向误差表、三条预注册的过线。*
""")
    _show(code, "summary.png", 1250)
    md(r"""
*两个回合的完整页（`M_tall_thin` 第 0 个回合和 `M_seen` 第 12 个回合，后者 K-GT 成功而 C0 失败；四组并排；面板 A 输入、B 地图、C 解码、D 三维方向、E 记录→计划表、F 动作块和距离曲线、G 结果和关键帧）：*
""")
    _show(code, "page_M_tall_thin_000.jpg", 1250)
    _show(code, "page_M_seen_012.jpg", 1250)
    md(r"""
**数字（事实，来自 `eval/summary.json`，每格 60 个配对回合）：** 成功 `M_seen` / `M_tall_thin` / `D_seen`：C0 22 / 6 / 38，I-GT 13 / 9，K-GT 18 / 7 / 22，K-Pred 7 / 3。`M_tall_thin` 上 K-GT − C0 = +1.7 点 [−6.7, +10.0]；K-GT − I-GT = −3.3 点 [−10.0, +3.3]；保留增益 (K-Pred − C0)/(K-GT − C0) = −3.00 [−6.0, +1.0]。三条线（≥ +10 点且区间不含 0；区间在 0 以上；≥ 0.5）都没过。K-GT 的首次接触点离真接触点更近（`M_tall_thin` 中位 2.5 cm，C0 4.3 cm，I-GT 3.3 cm），≤ 5 cm 的回合 56 / 49 / 36，成功率没有跟着涨。K-Pred 的计划记录有 56/60 离真接触点 > 3 cm（挑选类别：命中 4、位置偏 23、目标错 33；S3-2 是 14/80 命中）；头的 3 cm 命中率 15–17 %（S3-2 17.3 %，口径不同）。

**限制：** 一个种子、每格 60 个回合；K-GT − C0 同时包含“计划”和“多出来的反事实回合”；C0 只训练了 4000 步，三个格都低于 S4-0 的底座（48000 步）。不写主结论：R2 要先由成员确认。完整记录：`docs/vla/2026-12-11_VLA_branch_类别泛化_S5-1_主实验.md`。

**在模拟器里看一个回合（四组并排，一条命令，CPU，离屏）：**
`source envs/server/robocasa365_env.sh; PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/s5_1_replay_groups.py --cell M_tall_thin --index 0 --out $W/runs/rc365_category/s5_1_v1/eval/M_tall_thin_000.mp4`
""")
