"""R2 review pack: one episode as one page, the four groups as four columns (review standard v1, sections 1 and 2; AFFO-66).

Header (id, task, cell, instance, seed, checkpoints, commit); A input (true contact green); B map and C decoding (K-Pred only: the other
groups read no learned map); D contact and directions; E record -> plan table; F actions (chunks, distance curves, gripper); G result and
four key frames. C0's B-E say there is no plan. A group that has no recording of the episode says so.
"""

from __future__ import annotations

import matplotlib.pyplot as plt

from affordance_vla.viz import r2_panels as P
from affordance_vla.viz.r0_style import INK, MUTE, no_data, setup
from affordance_vla.viz.r2_data import GROUPS, Bundle
from affordance_vla.viz.r2_kpred import panel_decode, panel_map

W_IN, H_IN = 16.0, 37.5
RATIOS = [
    0.55,
    2.7,
    0.3,
    2.7,
    2.7,
    2.7,
    3.3,
    5.3,
    2.3,
    1.5,
    5.3,
]  # header, A, group titles, B, C, D, E, F1, F3+F4, G text, G key frames
TITLES = {
    "C0": "C0 · no plan",
    "I-GT": "I-GT · category truth, per-demonstration training",
    "K-GT": "K-GT · category truth, category training",
    "K-Pred": "K-Pred · plan from the learned map",
    "K-Pred-Reg": "K-Pred-Reg · plan from route B (category registration)",
}


def header(row: dict, ckpts: dict, commit: str) -> tuple[str, str]:
    built = row.get("built") or {}
    what = built.get("instance") or built.get("handle") or ""
    scale = built.get("object_scale") or built.get("handle_scale")
    line1 = f"{row['cell']}_{row['index']:03d} · {row['task']} · cell {row['cell']} · seed {row['seed']} (index {row['index']}) · {what}{' scale ' + 'x'.join(f'{x:g}' for x in scale) if scale else ''}"
    line2 = (
        f"layout {row.get('layout_id')} / style {row.get('style_id')} · checkpoints: "
        + " · ".join(f"{g}: {c}" for g, c in ckpts.items())
        + f" · commit {commit}"
    )
    return line1, line2


def page(bundle: Bundle, cell: str, index: int, ckpts: dict, commit: str, groups: tuple[str, ...] = GROUPS):
    setup()
    present = {g: bundle.row(g, cell, index) for g in groups}
    ref = next(r for r in present.values() if r)
    eps = {g: bundle.episode(g, cell, index) if present[g] else None for g in groups}
    fig = plt.figure(figsize=(W_IN, H_IN))
    gs = fig.add_gridspec(
        len(RATIOS), len(groups), height_ratios=RATIOS, hspace=0.3, wspace=0.12, left=0.035, right=0.985, top=0.985, bottom=0.008
    )
    hd = fig.add_subplot(gs[0, :])
    hd.axis("off")
    l1, l2 = header(ref, ckpts, commit)
    hd.text(0, 0.9, l1, fontsize=11, fontweight="bold", va="top", color=INK)
    hd.text(0, 0.3, l2, fontsize=6.5, va="top", color=MUTE)
    first = next(e for e in eps.values() if e)
    P.panel_start([fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])], first, "")
    scene = fig.add_subplot(gs[1, 2:] if len(groups) > 2 else gs[1, 1:])
    scene.axis("off")
    scene.text(
        0,
        1,
        f"instruction: {first.info.get('lang', '')}\nA input: the two agent-view cameras at the start of the episode; the green star is the true contact point on the\n"
        "handle (category-level label, the S4-1 truth moved onto this instance). Same seed, so the groups see the same kitchen and object.",
        fontsize=7,
        va="top",
        color=INK,
    )
    for c, g in enumerate(groups):
        row, ep = present[g], eps[g]
        mismatch = row is not None and row["frame_match"] is False
        title = fig.add_subplot(gs[2, c])
        title.axis("off")
        title.text(
            0,
            0.5,
            TITLES[g] + (f" — {'SUCCESS' if row['success'] else 'FAIL'}" if row else ""),
            fontsize=8.5,
            fontweight="bold",
            va="center",
            color="#b3261e" if mismatch else INK,
        )
        if ep is None:
            for r in range(3, len(RATIOS)):
                no_data(fig.add_subplot(gs[r, c]), "this group has no recording of the episode", 7)
            continue
        steps = row["key_steps"]
        if g == "K-Pred":
            panel_map(fig, gs[3, c].subgridspec(4, 5, hspace=0.12, wspace=0.08), ep)
            c_axes = gs[4, c].subgridspec(1, 2, wspace=0.05)
            panel_decode([fig.add_subplot(c_axes[0]), fig.add_subplot(c_axes[1])], ep)
        elif g == "K-Pred-Reg":
            from affordance_vla.viz import s5_4_reg_panels as reg

            reg.panel_map(fig, gs[3, c].subgridspec(4, 5, hspace=0.12, wspace=0.08), ep)
            c_axes = gs[4, c].subgridspec(1, 2, wspace=0.05)
            reg.panel_decode([fig.add_subplot(c_axes[0]), fig.add_subplot(c_axes[1])], ep)
        else:
            _no_map(fig.add_subplot(gs[3, c]), ep, g)
            _no_map(fig.add_subplot(gs[4, c]), ep, g)
        d = gs[5, c].subgridspec(1, 2, wspace=0.25)
        P.panel_directions([fig.add_subplot(d[0]), fig.add_subplot(d[1])], ep, g)
        P.panel_record(fig.add_subplot(gs[6, c]), ep, g)
        f1 = gs[7, c].subgridspec(2, 2, hspace=0.2, wspace=0.05)
        P.panel_chunks([fig.add_subplot(f1[k // 2, k % 2]) for k in range(4)], ep, steps)
        f3 = gs[8, c].subgridspec(1, 2, width_ratios=[2.2, 1], wspace=0.3)
        P.panel_distance(fig.add_subplot(f3[0]), ep, steps)
        P.panel_gripper(fig.add_subplot(f3[1]), ep)
        gt = fig.add_subplot(gs[9, c])
        gt.axis("off")
        gt.text(0, 1, P.result_text(row), fontsize=7, va="top", color=INK, family="monospace")
        kf = gs[10, c].subgridspec(2, 2, hspace=0.18, wspace=0.05)
        P.panel_keyframes([fig.add_subplot(kf[k // 2, k % 2]) for k in range(4)], ep, steps)
    return fig


def _no_map(ax, ep, group: str) -> None:
    no_data(
        ax,
        P.NO_PLAN
        if group == "C0"
        else "this group reads no learned map: its plan is the category record of the instance",
        7,
    )
