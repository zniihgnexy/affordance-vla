"""Section of the review of 7 - 13 Dec 2026: route B, category 3D map registration (AFFO-71, S5-2 of AFFO-49; accepted 10 Dec).

Imported by `build_weekly_2026_12_07.py`, which provides `Image` and `S52` (`report/media/s5_2_category_reg`, the pages of the
task's own appendix `report/experiments/2026-12-10_s5_2_category_reg.ipynb`). The numbers are those of the delivery, which the
acceptance recomputation matched. Figure annotations are English, the text is Chinese.
"""

PAGES = ("thumbs_M_tall_thin_b_geo.jpg", "thumbs_M_seen_b_geo.jpg")
EPISODES = ("episode_M_tall_thin_000.jpg", "episode_M_tall_thin_005.jpg")


def category_reg_cells(md, code) -> None:
    md(r"""
## 13 · S5-2：路线 B，类别 3D map 配准（AFFO-71，12-10 验收通过）

**做了什么：**
- 离线基准：`M_seen`、`M_tall_thin` 各 60 个回合的开头帧，种子和 S4-0 相同。闭环正是在这一帧读 map。
- 路线 B 的主档 B-geo 只读两张深度图和相机参数，不读任何仿真实例信息；盲检 120 帧，结果逐字节相同。
- 对照：
  - S3-2 的 2D 头；
  - B-oracle：给出真目标，看配准本身的上限；
  - 真值 map 往返：检查基准和打分本身。

| 格 | 档 | 命中 ≤ 3 cm / 偏 3–10 cm / 错 > 10 cm | 命中率 | 对 S3-2 头的配对差 [95 %] |
|---|---|---|---|---|
| `M_tall_thin` | **B-geo** | **41 / 17 / 2** | **68.3 %** | **+68.3 [+56.7, +80.0]** |
| `M_tall_thin` | B-oracle | 44 / 15 / 1 | 73.3 % | +73.3 [+61.7, +83.3] |
| `M_tall_thin` | S3-2 头 | 0 / 25 / 35 | 0 % | — |
| `M_seen` | **B-geo** | **44 / 15 / 1** | **73.3 %** | **+71.7 [+60.0, +83.3]** |
| `M_seen` | S3-2 头 | 1 / 28 / 31 | 1.7 % | — |

- **过线：** 线是瘦高格命中 ≥ 50 %、选错 ≤ 10 %，B-geo 过了。
- **方向误差：** 瘦高格 B-geo 的闭合线中位 9.6°、接近方向 10.1°；S3-2 头是 69.2°、40.2°。
- 验收复算的数字和交付全部一致。
- **局限：**
  - 仿真深度没有噪声；
  - 调参用的开发帧上命中 0.825，基准帧上 0.683，开发帧偏乐观；
  - 每格 60 帧，区间约 ±12 点；
  - 这还是离线的 map 准确度，闭环在 AFFO-73。

下面是两格的全量缩略图，每格 60 帧，绿 = 命中，黄 = 偏，红 = 错。
""")
    for name in PAGES:
        code(f'Image(filename=str(S52 / "{name}"), width=1250)')
    md('命中页和"把手两路都看不见"的页：')
    for name in EPISODES:
        code(f'Image(filename=str(S52 / "{name}"), width=1250)')
