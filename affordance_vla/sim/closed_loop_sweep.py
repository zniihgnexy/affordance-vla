"""Sweeps of closed-loop episodes (tasks x episodes x perturbation sizes), their result rows and success tables.

A result row is one episode: {task, episode, shift_m, shift_deg, success, held, placed, steps, video}. The same
rows and `success_table` serve every closed-loop test, LIBERO now and RoboCasa365 later.
"""
from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path

from affordance_vla.analysis.rc365_stats import wilson
from affordance_vla.sim.closed_loop import Episode, write_video

DIRECTIONS_DEG = (0.0, 90.0, 180.0, 270.0)  # the grasp point is moved along +x, +y, -x, -y in turn


def row_of(episode: Episode, video: Path | None = None) -> dict:
    """The row of one episode: its extras, outcome and step count (and the video written for it, if any)."""
    return {**episode.extras, "success": episode.success, "steps": episode.steps,
            "phases": [list(item) for item in episode.phases], "video": str(video) if video else None}


def success_table(rows: Iterable[dict], keys: Sequence[str], outcome: str = "success") -> list[dict]:
    """Per group of `keys`: n, wins, rate and the Wilson 95 % interval of `outcome` (a boolean column)."""
    groups: dict[tuple, list[bool]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(bool(row[outcome]))
    table = []
    for group, flags in sorted(groups.items()):
        low, high = wilson(sum(flags), len(flags))
        table.append({**dict(zip(keys, group)), "n": len(flags), "wins": sum(flags),
                      "rate": sum(flags) / len(flags), "low": low, "high": high})
    return table


def shift_direction(shift_m: float, episode: int) -> float:
    """Direction (degrees) of the shift for an episode: none without a shift, else cycling through four."""
    return DIRECTIONS_DEG[episode % len(DIRECTIONS_DEG)] if shift_m > 0 else 0.0


def libero_grasp_sweep(config: dict, suite_name: str, tasks: Sequence[int], episodes: Sequence[int],
                       shifts: Sequence[float], out_dir: Path | None = None, video_episodes: int = 1,
                       echo=print) -> list[dict]:
    """The scripted grasp on each task x shift x episode (closed loop, offscreen). The first `video_episodes`
    episodes of every (task, shift) are filmed into `out_dir`; rows are also written to out_dir/results.json."""
    from affordance_vla.sim.closed_loop_libero import run_libero_grasp
    from affordance_vla.sim.episode import make_env

    rows: list[dict] = []
    for task in tasks:
        suite, _, env = make_env(suite_name, task, int(config["scene"]["seed"]), cameras=False)
        for shift in shifts:
            for k, episode in enumerate(episodes):
                film = out_dir is not None and k < video_episodes
                result = run_libero_grasp(config, env, suite, task, episode, shift, shift_direction(shift, episode),
                                          record=film)
                video = None
                if film:
                    name = f"task{task}_shift{round(shift * 100)}cm_ep{episode}.mp4"
                    video = write_video(result.frames, out_dir / name, label=f"task {task}  shift {shift * 100:.0f} cm")
                rows.append(row_of(result, video))
                echo(f"task {task} shift {shift * 100:.0f} cm episode {episode}: "
                     f"{'success' if result.success else 'failure'} ({result.steps} steps, "
                     f"held={result.extras['held']})")
                if out_dir is not None:
                    (out_dir / "results.json").write_text(json.dumps(rows, indent=1))
        env.close()
    return rows
