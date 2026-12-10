"""R0 review: the summary figures that open the notebook (matplotlib): the flow overview of one success and one
wrong-target episode, the error distribution of the 80 selected contacts per task, the attribution of the 80 episodes and
the typical wrong-map episode of every task. Which episodes stand in for the rest is decided here by a rule, not by eye
(see each function's docstring).
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from affordance_vla.viz.draw import heat, show_image
from affordance_vla.viz.r0_data import Bundle, Episode, hit_class
from affordance_vla.viz.r0_maps_fig import SIZE
from affordance_vla.viz.r0_replay import KEY_EXT
from affordance_vla.viz.r0_style import CHECK_CM, HIT_COLOR, INK, MODEL, MUTE, OTHER, PLAN, TRUTH, no_data, setup

CLASS_ORDER = ("success", "followed_failed", "not_followed", "map_wrong")
CLASS_COLOR = {"success": "#1f9d6b", "followed_failed": "#d98a00", "not_followed": "#8a63c8", "map_wrong": "#d6432f"}
SUB_COLOR = {"wrong target": "#b3261e", "position off": "#e8826f"}


def _mark(ax, ep: Episode, view: int = 0, big: bool = False) -> None:
    """The decoded candidates, the selected one (red star) and the true contact (green star) on one view."""
    from affordance_vla.affordance.lift import project

    for k, c in enumerate(ep.candidates):
        uv, z = project(ep.cameras[view], np.asarray(c["point_s21"], float))
        if np.isfinite(uv).all() and z[0] > 0:
            ch = k == ep.chosen
            ax.scatter(
                *uv[0],
                s=(110 if big else 70) if ch else 14,
                marker="*" if ch else "o",
                c=MODEL if ch else OTHER,
                edgecolors="white",
                linewidths=0.6,
                zorder=5 + ch,
            )
    uv, z = project(ep.cameras[view], ep.truth["point"])
    if np.isfinite(uv).all() and z[0] > 0:
        ax.scatter(*uv[0], s=110 if big else 70, marker="*", c=TRUTH, edgecolors="white", linewidths=0.6, zorder=8)


def _is(ep: Episode, **kw) -> bool:
    return all(ep.row[k] == v for k, v in kw.items())


def pick_flow(b: Bundle) -> tuple[Episode, Episode]:
    """The first drawn success with states and the first drawn 'wrong target' with states, in (task, index) order."""
    eps = [e for e in b.episodes(drawn_only=True) if e.row["has_states"]]
    ok = next(e for e in eps if e.row["success_map_plan"])
    bad = next(e for e in eps if e.row["subclass"] == "wrong target")
    return ok, bad


def fig_flow(b: Bundle, media: Path | None = None):
    """Input -> map -> decode -> record -> plan -> action -> result, for the two episodes of `pick_flow`."""
    setup()
    eps = pick_flow(b)
    stages = ("1 input", "2 map (predicted)", "3 decode", "4 record", "5 plan (21 numbers)", "6 action", "7 result")
    fig, axes = plt.subplots(2, 7, figsize=(21, 7.4), gridspec_kw={"wspace": 0.14, "hspace": 0.28})
    for r, ep in enumerate(eps):
        a = axes[r]
        show_image(a[0], ep.rgb[0])
        a[0].set_xlabel(f"“{ep.lang[:46]}…”", fontsize=6.5, loc="left")
        if ep.view_maps is not None:
            show_image(a[1], ep.rgb[0], dim=0.35)
            heat(a[1], ep.view_maps[0].score, SIZE, "magma", 0, 1, 0.8, mask=ep.view_maps[0].score > 0.02)
        else:
            no_data(a[1], ep.no_map_reason)
        show_image(a[2], ep.rgb[0], dim=0.25)
        _mark(a[2], ep, 0, True)
        e = ep.errors
        a[2].set_xlabel(
            f"selected: {e['contact_cm']:.1f} cm from truth ({hit_class(e['contact_cm'])})",
            fontsize=7,
            loc="left",
            color=HIT_COLOR[hit_class(e["contact_cm"])],
        )
        a[3].axis("off")
        lines = [
            ("point", f"{e['contact_cm']:.1f} cm"),
            ("closing axis", f"{e['closing_deg']:.0f}°"),
            ("approach", f"{e['approach_deg']:.0f}°"),
            ("confidence", f"{ep.selected['confidence']:.2f}"),
            ("motion/turn/kind", "simulator"),
        ]
        for k, (n, v) in enumerate(lines):
            a[3].text(
                0.02,
                0.9 - 0.16 * k,
                f"{n}: {v}",
                fontsize=8.5,
                va="top",
                color=INK if k < 4 else "#8a6d00",
                bbox=None if k < 4 else {"fc": "#ffe98a", "ec": "none"},
            )
        a[4].axis("off")
        plan = np.asarray(ep.pred["plan"]["plan_first"], float)
        a[4].bar(range(21), plan, color=["#2f5de0"] * 12 + ["#c9a227"] * 9, width=0.8)
        a[4].axis("on")
        a[4].set_xticks([0, 3, 6, 9, 12, 15, 18])
        a[4].tick_params(labelsize=6)
        a[4].set_xlabel("blue: from the map (12), yellow: from the simulator (9)", fontsize=6.5)
        from affordance_vla.viz.r0_action import distance_curves

        c = distance_curves(ep, "map")
        a[5].plot(c["t"], c["to_given"], color=PLAN, label="to given contact")
        a[5].plot(c["t"], c["to_true"], color=TRUTH, label="to true contact")
        a[5].axhline(5, color=MUTE, ls="--", lw=0.6)
        a[5].set_xlabel("time (s); distance in cm", fontsize=6.5)
        a[5].tick_params(labelsize=6)
        a[5].legend(fontsize=6)
        end = None if media is None else media / f"{ep.id}_map_key_end.{KEY_EXT}"
        if end is not None and end.exists():
            import imageio.v2 as imageio

            a[6].imshow(imageio.imread(end))
            a[6].set_xticks([])
            a[6].set_yticks([])
        else:
            no_data(a[6], "key frame not rendered")
        a[6].set_xlabel(
            f"{'SUCCESS' if ep.row['success_map_plan'] else 'FAIL'}\n{ep.row['class_label']}",
            fontsize=7,
            loc="left",
            color=CLASS_COLOR[ep.row["class"]],
            fontweight="bold",
        )
        a[0].set_ylabel(f"{ep.row['task']}\nindex {ep.row['index']}", fontsize=8, fontweight="bold")
    for ax, name in zip(axes[0], stages):
        ax.set_title(name, fontsize=10, fontweight="bold", color=INK)
    fig.suptitle(
        "The chain, one success (top) and one wrong target (bottom): first drawn success / first drawn 'wrong target' with simulator states, in task and index order",
        x=0.01,
        ha="left",
        fontsize=9.5,
        color=MUTE,
    )
    return fig


def fig_error(b: Bundle):
    """Selected contact against the true contact, all 80 episodes, per task (strip plot), lines at 3 and 10 cm."""
    setup()
    tasks = sorted({r["task"] for r in b.table})
    fig, ax = plt.subplots(figsize=(11, 5.2))
    rng = np.random.default_rng(0)
    for k, task in enumerate(tasks):
        for r in (r for r in b.table if r["task"] == task):
            x = k + rng.uniform(-0.28, 0.28)
            err = r["map_error_cm"]
            ax.scatter(
                x,
                err if err is not None else 0,
                s=34,
                color=CLASS_COLOR["success"]
                if r["success_map_plan"]
                else HIT_COLOR[hit_class(err)]
                if False
                else "#444",
                marker="o" if r["success_map_plan"] else "x",
                zorder=4,
            )
    for y, name in zip(CHECK_CM, ("3 cm: hit", "10 cm: wrong target")):
        ax.axhline(y, color=MODEL, lw=0.9, ls="--")
        ax.text(len(tasks) - 0.45, y, name, fontsize=7.5, color=MODEL, va="bottom", ha="right")
    ax.set_yscale("log")
    ax.set_ylim(0.5, 400)
    ax.set_xticks(range(len(tasks)), [t.replace("PickPlace", "PickPlace\n") for t in tasks], fontsize=7.5)
    ax.set_ylabel("distance of the selected contact to the true one (cm, log)")
    ax.scatter([], [], marker="o", color=CLASS_COLOR["success"], label="episode succeeded (map plan)")
    ax.scatter([], [], marker="x", color="#444", label="episode failed (map plan)")
    ax.legend(fontsize=8, loc="upper left")
    n = len([r for r in b.table if r["map_error_cm"] is not None and r["map_error_cm"] <= 3])
    ax.set_title(
        f"Map contact error, 80 episodes: {n} within 3 cm, {sum(1 for r in b.table if r['subclass'] == 'position off')} at 3–10 cm, {sum(1 for r in b.table if r['subclass'] == 'wrong target')} beyond 10 cm",
        loc="left",
        fontsize=10,
    )
    return fig


def fig_attribution(b: Bundle):
    """Where the 80 episodes end up (class counts, with the sub-classes of 'map wrong'), and per task."""
    setup()
    tasks = sorted({r["task"] for r in b.table})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw={"width_ratios": [1, 1.5]})
    cnt = Counter(r["class_label"] for r in b.table)
    labels = [
        "success",
        "followed, failed",
        "map right, not followed",
        "map wrong: position off (3-10 cm)",
        "map wrong: wrong target (>10 cm)",
    ]
    colors = [
        CLASS_COLOR["success"],
        CLASS_COLOR["followed_failed"],
        CLASS_COLOR["not_followed"],
        SUB_COLOR["position off"],
        SUB_COLOR["wrong target"],
    ]
    vals = [cnt[lab] for lab in labels]
    a1.barh(range(5), vals, color=colors)
    a1.set_yticks(
        range(5),
        [
            lab.replace(" (3-10 cm)", "\n(3-10 cm)")
            .replace(" (>10 cm)", "\n(>10 cm)")
            .replace("map wrong: ", "map wrong:\n")
            for lab in labels
        ],
        fontsize=8,
    )
    for k, v in enumerate(vals):
        won = sum(1 for r in b.table if r["class_label"] == labels[k] and r["success_map_plan"])
        a1.text(v + 0.5, k, f"{v}  ({won} succeeded)", va="center", fontsize=8)
    a1.invert_yaxis()
    a1.set_xlim(0, 48)
    a1.set_title("Attribution of the 80 episodes (map plan)", loc="left", fontsize=10)
    left = np.zeros(len(tasks))
    for lab, col in zip(labels, colors):
        v = np.array([sum(1 for r in b.table if r["task"] == t and r["class_label"] == lab) for t in tasks])
        a2.barh(range(len(tasks)), v, left=left, color=col, label=lab)
        left += v
    a2.set_yticks(range(len(tasks)), [t.replace("PickPlace", "PickPlace\n") for t in tasks], fontsize=7.5)
    a2.invert_yaxis()
    for k, t in enumerate(tasks):
        m = sum(r["success_map_plan"] for r in b.table if r["task"] == t)
        g = sum(r["success_true_plan"] for r in b.table if r["task"] == t)
        a2.text(10.2, k, f"success: map plan {m}/10 · true plan {g}/10", va="center", fontsize=8)
    a2.set_xlim(0, 15.5)
    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.12, wspace=0.55)
    a2.set_title("Per task (10 episodes each)", loc="left", fontsize=10)
    return fig


def pick_typical(b: Bundle) -> list[Episode]:
    """Per task, the first (by index) episode whose map is wrong (selected contact more than 3 cm off)."""
    out = []
    for task in sorted({r["task"] for r in b.table}):
        rows = sorted((r for r in b.table if r["task"] == task and r["class"] == "map_wrong"), key=lambda r: r["index"])
        if rows:
            out.append(b.episode(rows[0]["id"]))
    return out


TYPICAL_HEAT_FLOOR = 0.3


def fig_typical(b: Bundle):
    """One typical wrong-map episode per task: both views, candidates, selected (red star), true contact (green star)."""
    setup()
    eps = pick_typical(b)
    fig, axes = plt.subplots(2, 4, figsize=(18, 9.6), gridspec_kw={"wspace": 0.06, "hspace": 0.2})
    drawn_maps = False
    for ax, ep in zip(axes.ravel(), eps):
        show_image(ax, ep.rgb[0], dim=0.2 if ep.view_maps is None else 0.35)
        if ep.view_maps is not None:  # the map's own high-score cells under the marks (panel B, left view)
            vm = ep.view_maps[0]
            heat(ax, vm.score, SIZE, "magma", 0, 1, 0.75, mask=vm.score > TYPICAL_HEAT_FLOOR)
            drawn_maps = True
        _mark(ax, ep, 0, True)
        e = ep.errors["contact_cm"]
        ax.set_title(f"{ep.row['task']}  idx {ep.row['index']}", loc="left", fontsize=9, fontweight="bold")
        ax.set_xlabel(
            f"{e:.1f} cm ({hit_class(e)}); {'success' if ep.row['success_map_plan'] else 'fail'}\nright place {'among' if ep.correct_in_candidates else 'NOT among'} the {len(ep.candidates)} candidates",
            fontsize=7.5,
            loc="left",
            color=HIT_COLOR[hit_class(e)],
        )
    fig.suptitle(
        "A typical wrong-map episode of every task: first with a selected contact more than 3 cm off, by index.  Red star: selected · green star: true contact · grey: other candidates"
        + (f" · heat: map score above {TYPICAL_HEAT_FLOOR}" if drawn_maps else ""),
        x=0.01,
        ha="left",
        fontsize=10,
        color=INK,
        y=0.94,
    )
    return fig
