"""R2 review pack: the panels of one episode page, one group per column (review standard v1, section 2; AFFO-66).

A input, B map, C decoding, D contact and directions, E record -> plan table, F actions, G result. A panel that cannot be drawn says
`no data: why` (r0_style.no_data), never vanishes. Colours are the standard's: truth green, what the map gives red, the plan given to the
policy blue, the executed path orange, candidates not selected grey, fields filled from the simulator on a yellow ground.
"""

from __future__ import annotations

import numpy as np

from affordance_vla.analysis.s4_0_draw import draw_overlay, frame_index, project
from affordance_vla.plan.rc365_plan import FAR_SCALE_M, quat_to_mat
from affordance_vla.viz.r0_style import GT_FILL, INK, MODEL, MUTE, OTHER, PATH, PLAN, TRUTH, fmt_vec, no_data
from affordance_vla.viz.r2_data import BundleEpisode

NO_PLAN = "no plan: C0 is trained and run without a plan"
ARROW_M = 0.05
FIELDS = (
    ("kind", slice(18, 21)),
    ("approach", slice(6, 9)),
    ("closing", slice(9, 12)),
    ("motion", slice(12, 15)),
    ("turn", slice(15, 18)),
)
PREDICTED = ("K-Pred", "K-Pred-Reg")  # groups whose plan comes from a learned map's record (AFFO-73: K-Pred-Reg)
GT_FIELDS = ("kind", "motion", "turn")  # K-Pred: filled from the simulator (`plan.gt_fields`)
KINDS = ("grasp", "slide", "hinge")


def first_plan(ep: BundleEpisode) -> dict | None:
    """The first policy query that carried a plan (the plan the policy started with), or None."""
    for q in ep.queries:
        if any(q["plan"][18:21]):
            return q
    return None


def true_in_obs_frame(ep: BundleEpisode) -> np.ndarray | None:
    point = (ep.plan.get("start") or {}).get("point_world")
    if point is None:
        return None
    rot, pos = quat_to_mat(ep.track["base_rot"][0]), ep.track["base_pos"][0]
    return rot.T @ (np.asarray(point, float) - pos)


def angle_deg(a, b, line: bool = False) -> float | None:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not np.linalg.norm(a) or not np.linalg.norm(b):
        return None
    c = float(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))
    return float(np.degrees(np.arccos(abs(c) if line else c)))


def panel_start(axes, ep: BundleEpisode, title: str) -> None:
    """A: the two cameras at the start, the true contact (green)."""
    point = (ep.plan.get("start") or {}).get("point_world")
    for ax, cam in zip(axes, ("left", "right")):
        frame = frame_index(ep.track["frame_step"], 0)
        ax.imshow(ep.frames(cam)[frame], extent=(0, 256, 256, 0))
        if point is not None:
            u, v = project(ep.track[f"cam_{cam}"][frame], np.asarray(point))[0]
            ax.plot(u, v, marker="*", color=TRUTH, ms=12, mec="black", mew=0.6)
        ax.set_xlim(0, 256), ax.set_ylim(256, 0), ax.set_xticks([]), ax.set_yticks([])
        ax.set_title(f"{title} {cam} (green star: true contact)", fontsize=7, loc="left")


def panel_record(ax, ep: BundleEpisode, group: str) -> None:
    """E: the plan the policy started with, field by field: value, truth, error, source."""
    ax.axis("off")
    q = first_plan(ep)
    if group == "C0" or q is None:
        no_data(ax, NO_PLAN if group == "C0" else "the plan was never given (no query carried a plan)", 8)
        return
    plan = np.asarray(q["plan"], float)
    truth = np.asarray(q.get("plan_true", plan), float)
    true_contact = true_in_obs_frame(ep)
    given = np.asarray(q["contact"], float)
    lines = [("field", "given", "true", "error", "source")]
    err = None if true_contact is None else 100 * float(np.linalg.norm(given - true_contact))
    src = "map decode" if group in PREDICTED else "category label"
    lines.append(
        (
            "contact (m)",
            fmt_vec(given, 2),
            fmt_vec(true_contact, 2),
            "-" if err is None else f"{err:.1f} cm",
            src,
        )
    )
    for name, sl in FIELDS:
        a, b = plan[sl], truth[sl]
        if name == "kind":
            lines.append(
                (
                    name,
                    KINDS[int(np.argmax(a))],
                    KINDS[int(np.argmax(b))],
                    "-",
                    "simulator" if group in PREDICTED else "category label",
                )
            )
        else:
            e = angle_deg(a, b, line=name == "closing")
            lines.append(
                (
                    name,
                    fmt_vec(a, 2),
                    fmt_vec(b, 2),
                    "-" if e is None else f"{e:.0f} deg",
                    "simulator" if group in PREDICTED and name in GT_FIELDS else src,
                )
            )
    widths = (0.19, 0.28, 0.28, 0.10, 0.15)
    for r, row in enumerate(lines):
        x = 0.0
        for w, cell in zip(widths, row):
            fill = GT_FIELDS and group in PREDICTED and row[0] in GT_FIELDS and r > 0
            ax.text(
                x,
                1 - r * 0.15,
                cell,
                transform=ax.transAxes,
                fontsize=4.6,
                va="top",
                family="monospace",
                fontweight="bold" if r == 0 else "normal",
                bbox={"facecolor": GT_FILL, "lw": 0, "pad": 0.5} if fill else None,
            )
            x += w
    ax.text(
        0,
        1 - len(lines) * 0.15,
        "plan vector: 21 numbers, obs base frame, reach scaled by %.2f m (given = what the policy read at its first query)"
        % FAR_SCALE_M,
        transform=ax.transAxes,
        fontsize=5.2,
        va="top",
        color=MUTE,
    )


def panel_directions(axes, ep: BundleEpisode, group: str) -> None:
    """D: contact and directions in the base frame, top view (x, y) and front view (x, z); arrows 5 cm long."""
    q = first_plan(ep)
    if group == "C0" or q is None:
        for ax in axes:
            no_data(ax, NO_PLAN if group == "C0" else "no plan was given", 7)
        return
    plan, truth = np.asarray(q["plan"], float), np.asarray(q.get("plan_true", q["plan"]), float)
    given, true = np.asarray(q["contact"], float), true_in_obs_frame(ep)
    colour = MODEL if group in PREDICTED else PLAN
    for ax, (i, j), name in zip(axes, ((0, 1), (0, 2)), ("top (x, y)", "front (x, z)")):
        for contact, vecs, c in ((true, truth, TRUTH), (given, plan, colour)):
            if contact is None:
                continue
            ax.plot(contact[i], contact[j], marker="o", color=c, ms=5)
            for sl, style in ((slice(6, 9), "-"), (slice(9, 12), "--"), (slice(12, 15), ":")):
                v = vecs[sl]
                if np.linalg.norm(v):
                    d = ARROW_M * v / np.linalg.norm(v)
                    ax.annotate(
                        "",
                        xy=(contact[i] + d[i], contact[j] + d[j]),
                        xytext=(contact[i], contact[j]),
                        arrowprops={"arrowstyle": "->", "color": c, "lw": 1.1, "ls": style},
                    )
        ax.set_aspect("equal"), ax.tick_params(labelsize=5), ax.set_title(f"{name}, m", fontsize=6, loc="left")
        ax.grid(alpha=0.25)
    err = None if true is None else 100 * np.linalg.norm(given - true)
    axes[0].text(
        0.02,
        0.02,
        "contact %s   closing %s   approach %s\n(solid: approach, dashed: closing line, dotted: motion; 5 cm)"
        % ("-" if err is None else f"{err:.1f} cm", _deg(plan[9:12], truth[9:12], True), _deg(plan[6:9], truth[6:9])),
        transform=axes[0].transAxes,
        fontsize=5,
        color=INK,
        va="bottom",
        bbox={"facecolor": "white", "alpha": 0.8, "lw": 0},
    )


def _deg(a, b, line: bool = False) -> str:
    e = angle_deg(a, b, line)
    return "-" if e is None else f"{e:.0f} deg"


def panel_chunks(axes, ep: BundleEpisode, steps: dict) -> None:
    """F1: action chunks of the first three queries and the last one before the contact, left camera, with the executed path."""
    before = [k for k, s in enumerate(ep.chunks["step"]) if s <= steps["contact"]]
    picks = list(dict.fromkeys([*range(min(3, len(ep.chunks["step"]))), *before[-1:]]))[: len(axes)]
    for ax, k in zip(axes, picks):
        draw_overlay(ax, ep.overlay("left", int(ep.chunks["step"][k])))
        ax.set_title(f"query {k} (step {int(ep.chunks['step'][k])})", fontsize=5.5, loc="left", pad=1)
    for ax in axes[len(picks) :]:
        no_data(ax, "fewer queries", 6)


def distance_series(ep: BundleEpisode) -> dict:
    eef = ep.track["eef"]
    point = (ep.plan.get("start") or {}).get("point_world")
    out = {"to_true": None if point is None else np.linalg.norm(eef - np.asarray(point), axis=1) * 100, "to_plan": None}
    worlds = [
        (q["step"], q.get("contact_world"))
        for q in ep.queries
        if q.get("contact_world") is not None and any(q["plan"][18:21])
    ]
    if worlds:
        plan = np.full(len(eef), np.nan)
        for (s, w), nxt in zip(worlds, [*(x[0] for x in worlds[1:]), len(eef)]):
            plan[s:nxt] = np.linalg.norm(eef[s:nxt] - np.asarray(w), axis=1) * 100
        out["to_plan"] = plan
    return out


def panel_distance(ax, ep: BundleEpisode, steps: dict) -> None:
    """F3: gripper to the plan's contact (blue) and to the true contact (green), cm, with the 3 and 5 cm lines."""
    d = distance_series(ep)
    t = np.arange(len(ep.track["eef"]))
    if d["to_true"] is not None:
        ax.plot(t, d["to_true"], color=TRUTH, lw=1.2, label="to true contact")
    if d["to_plan"] is not None:
        ax.plot(t, d["to_plan"], color=PLAN, lw=1.0, ls="--", label="to plan contact")
    for y in (3, 5):
        ax.axhline(y, color=OTHER, lw=0.6, ls=":")
    ax.axvline(steps["contact"], color=PATH, lw=1.0)
    event = ep.plan.get("event_step")
    if event is not None:
        ax.axvline(event, color=MUTE, lw=0.8, ls="--")
    (
        ax.set_ylim(0, min(80, float(np.nanmax(d["to_true"])) if d["to_true"] is not None else 80)),
        ax.tick_params(labelsize=5),
    )
    (
        ax.set_title("distance, cm (orange: first contact; grey: plan ends)", fontsize=5.8, loc="left"),
        ax.legend(fontsize=5, frameon=False),
    )


def panel_gripper(ax, ep: BundleEpisode) -> None:
    ax.plot(ep.track["opening"], color=PATH, lw=1.0)
    ax.set_title("gripper opening", fontsize=5.8, loc="left"), ax.tick_params(labelsize=5)


def panel_keyframes(axes, ep: BundleEpisode, steps: dict) -> None:
    for ax, name in zip(axes, ("approach", "contact", "post", "end")):
        draw_overlay(ax, ep.overlay("left", steps[name]))
        extra = (
            " (closest approach, no contact)"
            if name == "contact" and steps["contact_kind"] == "closest approach"
            else ""
        )
        ax.set_title(
            f"{ {'post': '1 s after contact'}.get(name, name) } · step {steps[name]}{extra}",
            fontsize=5.3,
            loc="left",
            pad=1,
        )


def result_text(row: dict) -> str:
    sub = f" ({row['sub']})" if row["sub"] else ""
    nums = []
    if row["record_cm"] is not None:
        nums.append(f"record contact {row['record_cm']:.1f} cm from the true point")
    nums.append(
        "no first event"
        if row["first_event_cm"] is None
        else f"first event {row['first_event_cm']:.1f} cm from the true point"
    )
    return f"{'SUCCESS' if row['success'] else 'FAIL'} · class: {row['class']}{sub}\n" + "\n".join(nums)
