"""S5-4 review story: figure 3 (actions), figure 4 (result), the handle check and the numbers under the figures; see s5_4_story."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from affordance_vla.viz import r2_panels as P
from affordance_vla.viz import s5_4_reg_panels as reg
from affordance_vla.viz.r0_style import MUTE, TRUTH, setup
from affordance_vla.viz.s5_4_story_base import COLOURS, NAMES, ORDER, W_IN, Story, _tag, _title, base_frame


# ---- figure 3: actions -----------------------------------------------------------------------------------------------------
def _first_contact(ep, row) -> int:
    return int(row["key_steps"]["contact"])


def action_figure(story: Story):
    setup()
    fig = plt.figure(figsize=(W_IN, 13.5))
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[1.35, 0.95],
        width_ratios=[1.05, 1.0],
        hspace=0.08,
        wspace=0.12,
        left=0.04,
        right=0.985,
        top=0.935,
        bottom=0.02,
    )
    _title(fig, "Figure 3 · the actions, all groups in one view", story.head())
    ax3 = fig.add_subplot(gs[0, 0], projection="3d")
    truth_ep = next(iter(story.eps.values()))
    true_c = P.true_in_obs_frame(truth_ep)
    for g, ep in story.eps.items():
        path = base_frame(ep, ep.track["eef"])
        ax3.plot(*path.T, color=COLOURS[g], lw=2.0, label=NAMES[g])
        c = _first_contact(ep, story.rows[g])
        ax3.scatter(*path[c], color=COLOURS[g], s=40, marker="o", depthshade=False)
    if true_c is not None:
        ax3.scatter(*true_c, color=TRUTH, s=260, marker="*", edgecolors="white", depthshade=False, label="true contact")
    allp = np.concatenate([base_frame(e, e.track["eef"]) for e in story.eps.values()])
    lo, hi = allp.min(axis=0) - 0.03, allp.max(axis=0) + 0.03
    ax3.set_xlim(lo[0], hi[0]), ax3.set_ylim(lo[1], hi[1]), ax3.set_zlim(lo[2], hi[2])
    ax3.set_box_aspect(hi - lo)
    ax3.set_xlabel("x (m)"), ax3.set_ylabel("y (m)"), ax3.set_zlabel("z (m)")
    ax3.tick_params(labelsize=8)
    ax3.view_init(elev=28, azim=-60)
    ax3.legend(fontsize=9, frameon=False, loc="upper left")
    ax3.set_title("F · gripper path, base frame (dot: first contact)", fontsize=11, loc="left")
    right = gs[0, 1].subgridspec(2, 1, height_ratios=[1.5, 1], hspace=0.3)
    ad = fig.add_subplot(right[0])
    for g, ep in story.eps.items():
        d = P.distance_series(ep)["to_true"]
        if d is not None:
            ad.plot(d, color=COLOURS[g], lw=2.0, label=NAMES[g])
            ad.axvline(_first_contact(ep, story.rows[g]), color=COLOURS[g], lw=0.9, ls=":")
    for y in (3, 5):
        ad.axhline(y, color="#8d8d8d", lw=0.8, ls="--")
        ad.text(2, y + 0.6, f"{y} cm", fontsize=8, color=MUTE)
    (
        ad.set_ylim(0, 40),
        ad.set_xlabel("environment step", fontsize=9),
        ad.set_ylabel("distance to the TRUE contact (cm)", fontsize=9),
    )
    ad.tick_params(labelsize=9)
    ad.set_title("F · distance to the true contact (dotted: first contact)", fontsize=10.5, loc="left")
    ad.legend(fontsize=9, frameon=False)
    ag = fig.add_subplot(right[1])
    for g, ep in story.eps.items():
        ag.plot(ep.track["opening"], color=COLOURS[g], lw=1.6)
    ag.set_xlabel("environment step", fontsize=9), ag.set_ylabel("gripper opening", fontsize=9)
    ag.tick_params(labelsize=9)
    ag.set_title("F · gripper opening over time", fontsize=10.5, loc="left")
    ep = story.eps.get("K-Pred-Reg")
    if ep is not None:
        cg = gs[1, :].subgridspec(1, 4, wspace=0.04)
        axes = [fig.add_subplot(cg[k]) for k in range(4)]
        P.panel_chunks(axes, ep, story.rows["K-Pred-Reg"]["key_steps"])
        before = [k for k, st in enumerate(ep.chunks["step"]) if st <= story.rows["K-Pred-Reg"]["key_steps"]["contact"]]
        picks = list(dict.fromkeys([*range(min(3, len(ep.chunks["step"]))), *before[-1:]]))[:4]
        for ax, k in zip(axes, picks):
            ax.set_title("")
            _tag(ax, f"K-Pred-Reg · query {k} · step {int(ep.chunks['step'][k])}", 10)
    return fig


# ---- figure 4: the result --------------------------------------------------------------------------------------------------
def result_figure(story: Story):
    setup()
    groups = [g for g in ORDER if g in story.eps]
    height = 3.5 * len(groups) + 1.0
    fig = plt.figure(figsize=(W_IN, height))
    gs = fig.add_gridspec(
        len(groups),
        5,
        width_ratios=[1.2, 1, 1, 1, 1],
        hspace=0.04,
        wspace=0.03,
        left=0.012,
        right=0.995,
        top=1 - 0.9 / height,
        bottom=0.01,
    )
    _title(fig, "Figure 4 · the result: approach, contact, 1 s after contact, end", story.head())
    for r, g in enumerate(groups):
        row, ep = story.rows[g], story.eps[g]
        t = fig.add_subplot(gs[r, 0])
        t.axis("off")
        verdict = "SUCCESS" if row["success"] else "FAIL"
        lines = [NAMES[g], "", f"{verdict}", f"class: {row['class']}", *([f"({row['sub']})"] if row["sub"] else [])]
        if row["record_cm"] is not None:
            lines.append(f"record contact {row['record_cm']:.1f} cm off")
        lines.append(
            "no first event" if row["first_event_cm"] is None else f"first event {row['first_event_cm']:.1f} cm off"
        )
        t.text(
            0,
            0.98,
            "\n".join(lines),
            fontsize=10.5,
            va="top",
            color=TRUTH if row["success"] else "#b3261e",
            linespacing=1.55,
        )
        axes = [fig.add_subplot(gs[r, 1 + k]) for k in range(4)]
        steps = row["key_steps"]
        P.panel_keyframes(axes, ep, steps)
        for ax, name in zip(axes, ("approach", "contact", "post", "end")):
            ax.set_title("")
            note = " (closest approach)" if name == "contact" and steps["contact_kind"] == "closest approach" else ""
            _tag(ax, f"{ {'post': '1 s after contact'}.get(name, name) } · step {steps[name]}{note}", 9)
    return fig


def missing(story: Story) -> list[str]:
    out = list(story.missing)
    if "K-Pred-Reg" in story.eps and reg.load(story.eps["K-Pred-Reg"]) is None:
        out.append("K-Pred-Reg: the frame / plan files of route B are not in the bundle")
    elif "K-Pred-Reg" in story.eps and reg.load(story.eps["K-Pred-Reg"]).map is None:
        out.append("K-Pred-Reg: route B registered no handle on this frame, so its carried-score map is not drawn")
    if "K-Pred" in story.eps and story.eps["K-Pred"].kpred_episode() is None:
        out.append("K-Pred: the 2D head's frame / plan / dense-map files are not in the bundle")
    return out


# ---- appendix: is the true contact on the handle where route B reads far round the body? -------------------------------------
def handle_figure(geometry: dict, checks: dict, stems: list[str]):
    """Top view of four frames where route B's read is 40-65 deg round the body from the true contact: observed points (grey), the
    points of the handle region (green), the fitted body (circle), the read (purple), the true contact (green star)."""
    setup()
    fig, axes = plt.subplots(2, 2, figsize=(W_IN * 0.75, 12.6), gridspec_kw={"hspace": 0.18, "wspace": 0.12})
    axes = axes.ravel()
    for ax, stem in zip(axes, stems):
        g, c = geometry[stem], checks[stem]
        pts, handle = g["points"], g["handle"]
        ax.scatter(pts[~handle, 0], pts[~handle, 1], s=9, c="#b5b5b5", zorder=2, label="observed surface")
        ax.scatter(pts[handle, 0], pts[handle, 1], s=12, c="#1f9d6b", zorder=3, label="handle region (route B)")
        t = np.linspace(0, 2 * np.pi, 120)
        ax.plot(
            g["centre"][0] + g["radius"] * np.cos(t),
            g["centre"][1] + g["radius"] * np.sin(t),
            color=MUTE,
            lw=1.0,
            zorder=1,
        )
        ax.scatter(
            *g["read"][:2],
            s=240,
            marker="*",
            c=COLOURS["K-Pred-Reg"],
            edgecolors="white",
            zorder=6,
            label="route B read",
        )
        ax.scatter(*g["truth"][:2], s=240, marker="*", c=TRUTH, edgecolors="white", zorder=7, label="true contact")
        ax.set_aspect("equal"), ax.tick_params(labelsize=8), ax.grid(alpha=0.25)
        _tag(
            ax,
            f"{stem.replace('M_tall_thin_', 'seed ')}: read {c['read_cm']:.1f} cm off, {c['round_body_deg']:.0f} deg round the body",
            9,
        )
        ax.set_xlabel(
            f"true contact: {c['truth_r_cm'] - c['body_r_cm']:.1f} cm outside the body circle,\n"
            f"{c['truth_to_handle_obs_cm']:.1f} cm from the nearest handle point",
            fontsize=9,
        )
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    return fig


# ---- numbers under the figures (recomputable: the track of each group) -----------------------------------------------------
GRIPPER_CLOSED, GRIPPER_OPEN = (
    0.02,
    0.03,
)  # opening in m: closed below, open again above (start is 0.02 and rising, so the start is skipped)


def story_numbers(story: Story) -> list[dict]:
    """Per group: result, steps, the closest approach to the true contact (cm, step) and when the gripper closed / opened again."""
    out = []
    for g, ep in story.eps.items():
        d = P.distance_series(ep)["to_true"]
        opening = np.asarray(ep.track["opening"], float)
        wide = int(np.argmax(opening >= GRIPPER_OPEN))
        shut = (
            wide + int(np.argmax(opening[wide:] < GRIPPER_CLOSED)) if (opening[wide:] < GRIPPER_CLOSED).any() else None
        )
        reopened = None
        if shut is not None and (opening[shut:] >= GRIPPER_OPEN).any():
            reopened = shut + int(np.argmax(opening[shut:] >= GRIPPER_OPEN))
        row = story.rows[g]
        out.append(
            {
                "group": g,
                "success": bool(row["success"]),
                "steps": int(len(opening)) - 1,
                "min_cm": None if d is None else float(np.nanmin(d)),
                "min_step": None if d is None else int(np.nanargmin(d)),
                "gripper_closed": shut,
                "gripper_reopened": reopened,
            }
        )
    return out


def numbers_table(rows: list[dict]):
    """The `story_numbers` rows as a small DataFrame for the notebook (one line per group)."""
    import pandas as pd

    df = pd.DataFrame(rows)
    df["min_cm"] = df["min_cm"].round(1)
    return df.rename(
        columns={
            "min_cm": "closest to true contact (cm)",
            "min_step": "at step",
            "gripper_closed": "gripper closes at",
            "gripper_reopened": "gripper opens again at",
        }
    ).style.hide(axis="index")
