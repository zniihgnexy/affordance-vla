"""Full pages of the S4-0 failure gallery (AFFO-62), after the review standard v1 of AFFO-49 (R1, base policy rows).

One page per selected episode: header, A (input), B-E (no data: the base policy reads no map and gets no plan), F
(action chunks of the first three queries and the last one before the gripper is within 5 cm of the part, the
executed gripper path, the gripper-to-part distance curve with 3 and 5 cm lines, the gripper opening), G (result,
failure attribution with the numbers, four key frames). Colours: truth green, executed gripper path orange, action
chunk blue (light to dark over its 16 steps).

Honest limits, written on the pages: the part's position stands for the true contact point (for the mug it is the
mug's centre, not the handle; the evaluation recorded no handle point and no object outline); the action chunk is
drawn with the fitted scale of `s4_0_draw` (direction and relative size only); `frame_match` is not applicable (no map).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from affordance_vla.analysis.rc365_failures import classify_failure
from affordance_vla.analysis.s4_0_draw import Episode, what_of

NEAR_CM = 5.0
HIT_CM = 3.0
HZ = 20  # control steps per second
NO_DATA = "No data: the base policy reads no affordance map and gets no plan (S4-0 evaluates the base)."
CHUNK_QUERIES = 3
GREEN, ORANGE, BLUE = "#2ca02c", "#ff7f0e", "#1f77b4"


def attribute(episode: Episode, row: dict) -> dict[str, Any]:
    """Failure attribution with the standard's four classes and the number behind it (record-wrong: not applicable)."""
    distance = episode.distance_cm()
    closest = int(np.argmin(distance))
    near = np.flatnonzero(distance <= NEAR_CM)
    out = {"closest_cm": round(float(distance[closest]), 1), "closest_step": closest,
           "first_within_5cm": int(near[0]) if len(near) else None,
           "end_class": None if row["success"] else classify_failure(row["task"], row["trace"])}
    if row["success"]:
        out |= {"class": "success", "why": ""}
    elif distance[closest] > NEAR_CM:
        out |= {"class": "action did not follow",
                "why": f"closest approach to the true contact point {distance[closest]:.1f} cm > {NEAR_CM:g} cm"}
    else:
        out |= {"class": "error after contact",
                "why": f"reached {distance[closest]:.1f} cm at step {closest}, then failed ({out['end_class']})"}
    return out


def header_text(episode: Episode, row: dict, ckpt: str, commit: str) -> str:
    """Page header: id, task, condition, instance / part model, group, seed, checkpoint, commit, result."""
    info = episode.info
    return (f"{info['cell']} #{info['index']:02d}  |  task {info['task']}  |  condition {info['cell']}  |  "
            f"instance / part model: {what_of(episode)}  |  group: AFFO-16 base policy, no plan  |  "
            f"seed {info['seed']}\n"
            f"checkpoint {ckpt}  |  code {commit}  |  instruction: {info['lang']}  |  frame_match: n/a (no map)  |  "
            f"result: {'SUCCESS' if row['success'] else 'FAIL'}")


def _image(ax, over: dict[str, Any], star: bool = True) -> None:
    ax.imshow(over["image"], extent=(0, 256, 256, 0))
    if "past" in over:
        ax.plot(*over["past"].T, color=ORANGE, lw=1.6)
    if star:
        ax.plot(*over["part"], marker="*", color=GREEN, ms=12, mec="black", mew=0.6)
    ax.set_xlim(0, 256)
    ax.set_ylim(256, 0)
    ax.set_xticks([])
    ax.set_yticks([])


def _chunk(ax, over: dict[str, Any]) -> None:
    import matplotlib.pyplot as plt

    _image(ax, over)
    points, colours = over["chunk"], plt.cm.Blues(np.linspace(0.25, 1.0, len(over["chunk"]) - 1))
    for k in range(len(points) - 1):
        ax.plot(points[k: k + 2, 0], points[k: k + 2, 1], color=colours[k], lw=2.4)


def _text_panel(ax, title: str, text: str) -> None:
    ax.axis("off")
    ax.text(0.0, 0.95, f"{title}  {text}", fontsize=8, va="top", ha="left", transform=ax.transAxes, color="#333333")


def episode_page(episode: Episode, row: dict, ckpt: str, commit: str):
    """One full page (matplotlib figure) of an episode: header, A, B-E, F, G."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    moments = episode.moments()
    steps = np.asarray(episode.chunks["step"])
    distance, attr = episode.distance_cm(), attribute(episode, row)
    fig = plt.figure(figsize=(12.5, 13.5))
    grid = fig.add_gridspec(7, 4, height_ratios=[0.45, 3.0, 0.35, 3.0, 2.4, 0.35, 3.0], hspace=0.3, wspace=0.08,
                           top=0.93, bottom=0.03, left=0.05, right=0.97)
    fig.text(0.02, 0.992, header_text(episode, row, ckpt, commit), fontsize=7.5, va="top",
             color="red" if not row["success"] else "black")
    # A: the input, both cameras at their first frame (256 px shown larger); green star = true part position
    for c, camera in enumerate(("left", "right")):
        ax = fig.add_subplot(grid[1, c])
        over = episode.overlay(camera, 0)
        _image(ax, {**over, "past": np.empty((0, 2))})
        ax.set_title(f"A  input, {camera} camera, step 0", fontsize=7.5)
    ax = fig.add_subplot(grid[1, 2:])
    _text_panel(ax, "A", f"instruction: \"{episode.info['lang']}\"\n\ngreen star = true part position "
                f"(the mug's centre, or the drawer's handle);\nthe thin green 3D truth outline: no data, not recorded "
                f"in this evaluation;\nplan, record and map: none (base policy).")
    ax = fig.add_subplot(grid[2, :])
    _text_panel(ax, "B-E  affordance map, decoding, 3D view, record and plan:", NO_DATA)
    # F: action chunks (first three queries and the last before the gripper is within 5 cm of the part)
    last = int(np.searchsorted(steps, attr["first_within_5cm"] if attr["first_within_5cm"] is not None
                               else attr["closest_step"], side="right")) - 1
    queries = list(dict.fromkeys([*range(min(CHUNK_QUERIES, len(steps))), max(last, 0)]))[:4]
    for c, query in enumerate(queries):
        ax = fig.add_subplot(grid[3, c])
        _chunk(ax, episode.chunk_overlay("left", query))
        ax.set_title(f"F  chunk {query} (step {steps[query]})" + (" = last before 5 cm" if query == last else ""),
                     fontsize=7.5)
    t = np.arange(len(distance)) / HZ
    ax = fig.add_subplot(grid[4, :2])
    ax.plot(t, distance, color=ORANGE, label="gripper to true contact point (part position)")
    ax.axhline(HIT_CM, color="grey", ls=":", label="3 cm")
    ax.axhline(NEAR_CM, color="grey", ls="--", label="5 cm")
    if attr["first_within_5cm"] is not None:
        ax.axvline(attr["first_within_5cm"] / HZ, color=GREEN, lw=1, label="first within 5 cm")
    ax.axvline((len(distance) - 1) / HZ, color="black", lw=1, label="episode end (no plan: no plan end)")
    ax.set_ylim(0, max(30, float(np.percentile(distance, 90))))
    ax.set_xlabel("time (s)", fontsize=7)
    ax.set_ylabel("distance (cm)", fontsize=7)
    ax.set_title("F  distance to the true contact point (plan contact: no data, no plan)", fontsize=7.5)
    ax.legend(fontsize=6, loc="upper right")
    ax.tick_params(labelsize=7)
    ax = fig.add_subplot(grid[4, 2:])
    ax.plot(t, episode.track["opening"] * 1000, color=ORANGE)
    ax.set_xlabel("time (s)", fontsize=7)
    ax.set_ylabel("gripper opening (mm per finger)", fontsize=7)
    ax.set_title("F  gripper opening over time", fontsize=7.5)
    ax.tick_params(labelsize=7)
    # G: result, attribution, four key frames
    for c, moment in enumerate(("approach", "contact", "after contact", "end")):
        ax = fig.add_subplot(grid[6, c])
        _image(ax, episode.overlay("left", moments[moment]))
        note = " = contact + 1 s" if moment == "after contact" else ""
        ax.set_title(f"G  {moment} (step {moments[moment]}){note}", fontsize=7.5)
    ax = fig.add_subplot(grid[5, :])
    _text_panel(ax, "G", f"result: {'SUCCESS' if row['success'] else 'FAIL'}  |  attribution: {attr['class']}"
                + (f"  |  {attr['why']}" if attr["why"] else "") + "  |  record-wrong class: n/a (no record)")
    return fig
