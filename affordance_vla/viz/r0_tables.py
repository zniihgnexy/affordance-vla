"""R0 review panel E (record -> plan tables) and the text of panel G (result and attribution).

Row = field | predicted | truth | error | unit | frame | source. Source is one of: `map decode`, `template`,
`sim (GT)`. Fields filled from the simulator are NOT the map's work and are drawn on a yellow ground. The record is
`interaction_record/v1` of the selected grasp (heads' frame `s2_1_scene`); the plan is the 21 numbers given to the
policy at its first query (base frame `rc365_base`, AFFO-20), the truth the oracle's plan at the same state.
"""

from __future__ import annotations

import numpy as np

from affordance_vla.plan.rc365_plan import SLICES
from affordance_vla.viz.r0_data import PLAN_SOURCE, Episode, hit_class
from affordance_vla.viz.r0_style import GT_FILL, INK, MUTE, fmt_vec

PLAN_UNIT = {
    "reach_far": "(contact−gripper) / 10 cm",
    "reach_near": "tanh((contact−gripper) / 2 cm)",
    "approach": "unit vector",
    "closing": "unit line (sign fixed)",
    "motion": "unit vector",
    "turn": "sign × joint axis",
    "kind": "one-hot: grasp, slide, hinge",
}
CLASS_TEXT = {
    "map_wrong": "record wrong (selected point more than 3 cm from the true contact)",
    "not_followed": "record right, the actions did not follow it",
    "followed_failed": "followed the plan, failed after the contact",
    "success": "success",
}


def record_rows(ep: Episode) -> list[tuple]:
    """(field, predicted, truth, error, unit, frame, source) of the selected grasp."""
    s, t, e = ep.selected, ep.truth, ep.errors
    rec, frame = ep.record, "s2_1_scene"
    if rec is None or s is None:
        return [("record", "nothing decoded", "", "", "", "", "map decode")]
    g = rec.grasp(rec.selected)
    return [
        ("part.id / role", f"{rec.part.id} / {rec.part.role}", "", "", "", "base", "map decode"),
        ("part.source/conf.", f"{rec.part.source} / {rec.part.confidence:.2f}", "", "", "", "", "map decode"),
        ("grasp.id / kind", f"{g.id} / {g.kind}", t["kind"], "", "", "", "map decode"),
        (
            "grasp.point",
            fmt_vec(s["point"]),
            fmt_vec(t["point"]),
            f"{e['contact_cm']:.1f} cm",
            "m",
            frame,
            "map decode",
        ),
        (
            "grasp.approach",
            fmt_vec(s["approach"], 2),
            fmt_vec(t["approach"], 2),
            f"{e['approach_deg']:.0f}°",
            "unit vector",
            frame,
            "map decode",
        ),
        (
            "grasp.closing",
            fmt_vec(s["closing"], 2),
            fmt_vec(t["closing"], 2),
            f"{e['closing_deg']:.0f}°",
            "unit line",
            frame,
            "map decode",
        ),
        ("grasp.width/hold_w.", f"{g.width:.3f} / {g.hold_width:.3f}", "—", "", "m", "", "template"),
        (
            "motion",
            "None",
            "—" if t["motion"] is None else fmt_vec(t["motion"], 2),
            "",
            "unit vector",
            frame,
            "sim (GT)",
        ),
        ("confidence / selection", f"{s['confidence']:.2f} / {s['selection']:.2f}", "", "", "0–1", "", "map decode"),
        ("candidates", f"{len(ep.candidates)} (chosen c{ep.chosen})", "", "", "", "", "map decode"),
    ]


def plan_rows(ep: Episode) -> list[tuple]:
    """(slice, given, true, difference, unit, source) of the plan's 21 numbers, one row per named slice."""
    given = np.asarray(ep.pred["plan"]["plan_first"], float) if ep.pred["plan"].get("plan_first") else None
    true = np.asarray(ep.frames["gt_plan"], float)
    rows = []
    for name, sl in SLICES.items():
        g = None if given is None else given[sl]
        diff = "" if g is None else f"{np.linalg.norm(g - true[sl]):.2f}"
        rows.append(
            (
                f"plan[{sl.start}:{sl.stop}] {name}",
                fmt_vec(g, 2) if g is not None else "no plan",
                fmt_vec(true[sl], 2),
                diff,
                PLAN_UNIT[name],
                PLAN_SOURCE[name],
            )
        )
    return rows


def _grid(
    ax, header: tuple, rows: list[tuple], widths: list[float], source_col: int, title: str, size: float = 6.4
) -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    n = len(rows) + 1
    h = 1.0 / (n + 1)
    ax.text(0.0, 1.0, title, fontsize=8.5, fontweight="bold", va="top", color=INK)
    xs = np.concatenate([[0], np.cumsum(widths)])[:-1]
    for j, text in enumerate(header):
        ax.text(xs[j] + 0.004, 1 - 1.3 * h, text, fontsize=size, fontweight="bold", va="center", color=MUTE)
    for i, row in enumerate(rows):
        y = 1 - (i + 2.3) * h
        if str(row[source_col]).startswith("sim"):
            ax.add_patch(
                __import__("matplotlib").patches.Rectangle((0, y - h / 2), 1, h, color=GT_FILL, zorder=0, lw=0)
            )
        for j, text in enumerate(row):
            ax.text(
                xs[j] + 0.004,
                y,
                str(text),
                fontsize=size,
                va="center",
                color=INK,
                family="monospace" if j in (1, 2) else None,
                clip_on=True,
            )


def panel_tables(axes, ep: Episode) -> None:
    """E: the record table (axes[0]) and the plan table (axes[1])."""
    _grid(
        axes[0],
        ("field", "predicted", "truth", "error", "unit", "frame", "source"),
        record_rows(ep),
        [0.2, 0.24, 0.22, 0.07, 0.09, 0.09, 0.09],
        6,
        "E · interaction_record/v1 (selected grasp)",
    )
    _grid(
        axes[1],
        ("plan slice (21 numbers)", "given to the policy", "true plan", "|diff|", "unit / meaning", "source"),
        plan_rows(ep),
        [0.19, 0.2, 0.2, 0.06, 0.22, 0.13],
        5,
        "E · plan at the first query, base frame rc365_base   (yellow = filled from the simulator, not the map's)",
    )


def attribution_text(ep: Episode) -> tuple[str, list[str]]:
    """(headline, detail lines) of panel G: the class and the numbers that decide it."""
    r, plan = ep.row, ep.pred["plan"]
    err = r["map_error_cm"]
    klass = hit_class(err)
    lines = [
        f"learned-map plan: {'SUCCESS' if r['success_map_plan'] else 'FAIL'}    true plan, same seed: {'SUCCESS' if r['success_true_plan'] else 'FAIL'}"
    ]
    lines.append(f"class: {CLASS_TEXT[r['class']]}")
    if err is None:
        lines.append("selected contact: nothing decoded")
    else:
        lines.append(
            f"selected contact is {err:.1f} cm from the true contact ({klass}); the right place {'is' if ep.correct_in_candidates else 'is NOT'} among the {len(ep.candidates)} candidates"
        )
    d = plan.get("first_event_to_pred_m")
    lines.append(
        "first interaction event: none"
        if d is None
        else f"first interaction event at step {plan.get('first_event_step')}: {100 * d:.1f} cm from the planned contact, {100 * plan['distance_to_true']:.1f} cm from the true one"
    )
    if not r["frame_match"]:
        lines.append(
            "FRAME MISMATCH: the closed-loop episode's first picture differs from the one the map was read from (frame_match)"
        )
    return lines[0], lines[1:]


def panel_result_text(ax, ep: Episode) -> None:
    ax.axis("off")
    head, rest = attribution_text(ep)
    colour = "#1f9d6b" if ep.row["success_map_plan"] else "#d6432f"
    ax.text(0.0, 1.0, "G · result", fontsize=8.5, fontweight="bold", va="top")
    ax.text(0.0, 0.84, head, fontsize=8, va="top", color=colour, fontweight="bold")
    for k, line in enumerate(rest):
        ax.text(0.0, 0.68 - 0.15 * k, line, fontsize=7, va="top", color=INK, wrap=True)
