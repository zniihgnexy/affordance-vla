"""Helpers of the closed-loop simulator notebook (report/experiments/2026-11-30_closed_loop_sim_tests.ipynb).

Every function here either runs real closed-loop episodes (offscreen, CPU) through affordance_vla.sim.closed_loop_* or
draws what those episodes returned; nothing is replayed.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from affordance_vla.sim.closed_loop import Episode, tile_frames, write_video
from affordance_vla.sim.closed_loop_sweep import success_table

INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
SUCCESS, HELD = "#2a78d6", "#eb6834"


def film_shifts(config: dict, suite_name: str, task: int, episode: int, shifts: list[float], out: Path,
                shift_deg: float = 0.0) -> list[Episode]:
    """Run the same start state once per grasp-point shift, side by side in one mp4 at `out`; returns the episodes."""
    from affordance_vla.sim.closed_loop_libero import run_libero_grasp
    from affordance_vla.sim.episode import make_env

    suite, _, env = make_env(suite_name, task, int(config["scene"]["seed"]), cameras=False)
    episodes = [run_libero_grasp(config, env, suite, task, episode, shift, shift_deg) for shift in shifts]
    env.close()
    labels = [f"{s * 100:.0f} cm: {'success' if e.success else 'FAIL'}" for s, e in zip(shifts, episodes)]
    write_video(tile_frames([e.frames for e in episodes], labels), out, fps=10)
    return episodes


def curve_figure(rows: list[dict], title: str = "") -> plt.Figure:
    """Success rate and 'held after the lift' rate against the shift of the grasp point (pooled over tasks, 95 % Wilson
    band); one thin line per task for the success rate."""
    fig, axis = plt.subplots(figsize=(6.4, 3.6), facecolor=SURFACE)
    axis.set_facecolor(SURFACE)
    for task in sorted({row["task"] for row in rows}):
        per_task = success_table([r for r in rows if r["task"] == task], ["shift_m"])
        axis.plot([line["shift_m"] * 100 for line in per_task], [line["rate"] for line in per_task],
                  color=SUCCESS, alpha=0.25, lw=1)
    for outcome, colour, style, label in (("success", SUCCESS, "-", "task goal reached"),
                                          ("held", HELD, "--", "object in the gripper after the lift")):
        pooled = success_table(rows, ["shift_m"], outcome)
        x = np.array([line["shift_m"] * 100 for line in pooled])
        axis.plot(x, [line["rate"] for line in pooled], style, color=colour, lw=2.2, marker="o", label=label)
        if outcome == "success":
            axis.fill_between(x, [line["low"] for line in pooled], [line["high"] for line in pooled],
                              color=colour, alpha=0.15, lw=0)
    axis.set_xlabel("grasp point moved sideways by (cm)", color=INK)
    axis.set_ylabel("rate", color=INK)
    axis.set_ylim(-0.03, 1.05)
    axis.set_xticks(sorted({row["shift_m"] * 100 for row in rows}))
    axis.set_title(title, color=INK, fontsize=10, loc="left")
    axis.legend(frameon=False, fontsize=8, loc="lower left")
    axis.tick_params(colors=MUTED)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    fig.tight_layout()
    return fig


def direction_table(rows: list[dict], shift_m: float) -> list[dict]:
    """Success and 'held' by the direction of the shift, at one shift size."""
    chosen = [row for row in rows if abs(row["shift_m"] - shift_m) < 1e-9]
    held = {line["shift_deg"]: line for line in success_table(chosen, ["shift_deg"], "held")}
    return [{"direction": {0.0: "+x", 90.0: "+y", 180.0: "-x", 270.0: "-y"}[line["shift_deg"]],
             "success": f"{line['wins']}/{line['n']}", "held": f"{held[line['shift_deg']]['wins']}/{line['n']}"}
            for line in success_table(chosen, ["shift_deg"])]
