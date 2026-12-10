"""R0 review panel F (actions) and the key frames of panel G.

F: (1) the 16-step action chunks of every re-plan: not stored by S3-2 (only the executed actions of the 24 episodes
with states), so the panel says so; (2) the executed gripper path (orange) projected on the first picture, with the
contact the policy was given (blue) and the true contact (green); (3) the two distances over time with the 3 cm and 5 cm
lines, the first contact and the end of the plan; (4) the gripper opening. The path of an episode without states is the
trace relative to the base at the start: approximate (the base is assumed not to move; the episodes with states show how
far that is wrong). The true-plan run of the same seed is drawn beside the map-plan run.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from affordance_vla.affordance.lift import project
from affordance_vla.viz.draw import show_image
from affordance_vla.viz.r0_data import Episode
from affordance_vla.viz.r0_replay import KEY_EXT, KEY_NAMES
from affordance_vla.viz.r0_style import MODEL, MUTE, OTHER, PATH, PLAN, TRUTH, no_data

HZ = 20.0
KEY_TITLE = {"approach": "approach", "contact": "contact", "after": "1 s after contact", "end": "end"}


def distance_curves(ep: Episode, plan: str) -> dict:
    """Time (s), distance to the given contact and to the true contact (cm) at every trace step; `exact` says whether the
    base pose of every step was replayed."""
    steps, eef, exact = ep.gripper_path(plan)
    given, true = ep.contact_world_over_time(plan, steps)
    return {
        "t": steps / HZ,
        "to_given": 100 * np.linalg.norm(eef - given, axis=1),
        "to_true": 100 * np.linalg.norm(eef - true, axis=1),
        "exact": exact,
        "eef": eef,
    }


def _events(ep: Episode, plan: str) -> tuple[float | None, float | None]:
    p = (ep.pred if plan == "map" else ep.true)["plan"]
    first, end = p.get("first_event_step"), p.get("event_step")
    return (None if first is None else first / HZ), (None if end is None else end / HZ)


def panel_path(ax, ep: Episode) -> None:
    show_image(ax, ep.rgb[0], dim=0.3)
    cam = ep.cameras[0]
    for plan, style in (("map", "-"), ("true", (0, (3, 2)))):
        c = distance_curves(ep, plan)
        pts = ep.to_s21(c["eef"])
        uv, z = project(cam, pts)
        ok = np.isfinite(uv).all(1) & (z > 0)
        ax.plot(
            *uv[ok].T,
            color=PATH,
            lw=1.8 if plan == "map" else 1.1,
            ls=style,
            label=f"gripper, {'map plan' if plan == 'map' else 'true plan'}",
        )
        if ok.any():
            ax.scatter(*uv[ok][0], s=18, color=PATH, marker="s", zorder=5)
    for xyz, col, name in (
        (ep.truth["point"], TRUTH, "true contact"),
        (None if ep.selected is None else ep.selected["point"], PLAN, "planned contact (map)"),
    ):
        if xyz is None:
            continue
        uv, z = project(cam, xyz)
        if np.isfinite(uv).all() and z[0] > 0:
            ax.scatter(*uv[0], s=70, color=col, edgecolors="white", linewidths=1, zorder=6, label=name)
    ax.legend(fontsize=5.5, loc="lower left", frameon=True)
    exact = distance_curves(ep, "map")["exact"]
    ax.set_title("F · executed gripper path (first picture)", loc="left", fontsize=8.5)
    ax.set_xlabel(
        "path from replayed states (exact)" if exact else "path from the trace, base assumed fixed (approximate)",
        fontsize=6.5,
        color=MUTE,
        loc="left",
    )


def panel_chunks(ax) -> None:
    no_data(
        ax,
        "the 16-step action chunk of each re-plan was not stored\n(S3-2 kept only the executed actions, and only of the 24\nepisodes with states)",
        7,
    )
    ax.set_title("F · action chunks", loc="left", fontsize=8.5)


def panel_distance(ax, ep: Episode) -> None:
    for plan, ls, alpha in (("map", "-", 1.0), ("true", (0, (3, 2)), 0.8)):
        c = distance_curves(ep, plan)
        if plan == "true" or ep.selected is not None:
            ax.plot(
                c["t"],
                c["to_given"],
                color=PLAN,
                ls=ls,
                alpha=alpha,
                lw=1.5,
                label=f"to the contact given ({'map' if plan == 'map' else 'true'} plan)",
            )
        ax.plot(
            c["t"],
            c["to_true"],
            color=TRUTH,
            ls=ls,
            alpha=alpha,
            lw=1.5,
            label="to the true contact" if plan == "map" else "to the true contact (true-plan run)",
        )
        first, end = _events(ep, plan)
        for x, name in ((first, "first contact"), (end, "plan end")):
            if x is not None:
                ax.axvline(
                    x, color=MODEL if plan == "map" else OTHER, lw=0.8, ls=":" if name == "first contact" else "-."
                )
    for y in (3, 5):
        ax.axhline(y, color=MUTE, lw=0.6, ls="--")
        ax.text(ax.get_xlim()[1], y, f"{y} cm", fontsize=5.5, color=MUTE, ha="right", va="bottom")
    ax.set_ylim(0, None)
    ax.set_xlabel("time (s)", fontsize=6.5)
    ax.set_ylabel("distance (cm)", fontsize=6.5)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=5.3, loc="upper right", frameon=True)
    ax.set_title("F · distance to contacts (dotted: first contact, dash-dot: plan end)", loc="left", fontsize=8)


def panel_gripper(ax, ep: Episode) -> None:
    for plan, ls in (("map", "-"), ("true", (0, (3, 2)))):
        t, g = ep.gripper_opening(plan)
        ax.plot(t / HZ, g, color=PATH, ls=ls, lw=1.3, label="map plan" if plan == "map" else "true plan")
    ax.set_xlabel("time (s)", fontsize=6.5)
    ax.set_ylabel("finger joint (m)", fontsize=6.5)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=5.5)
    ax.set_title("F · gripper opening", loc="left", fontsize=8.5)


def panel_keyframes(axes, ep: Episode, media: Path | None) -> None:
    """G: four key frames of the map-plan run (approach, contact, 1 s after, end), read from `media`."""
    import imageio.v2 as imageio

    for ax, name in zip(axes, KEY_NAMES):
        f = None if media is None else media / f"{ep.id}_map_key_{name}.{KEY_EXT}"
        if f is not None and f.exists():
            ax.imshow(imageio.imread(f))
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(f"G · {KEY_TITLE[name]}", loc="left", fontsize=8)
        else:
            no_data(
                ax,
                "no simulator states for this episode\n(S3-2 kept states of index 0–2 only)"
                if not ep.row["has_states"]
                else "key frame not rendered",
            )
            ax.set_title(f"G · {KEY_TITLE[name]}", loc="left", fontsize=8)
