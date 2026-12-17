"""Open-loop gain of one checkpoint from its predictions on the snapshots (AFFO-53, Q7). numpy only.

`pred` is (N, V, 16, 12), the policy's normalised chunks on N snapshots under the variants of `s1_2_q7_infer.py`
(demo, real, ctrl0, ctrl1, noplan, blank_demo, blank_real, blank_ctrl0). The edit effect of the real alternative target
is `edit_effect(pred[demo], pred[real], label_change)`; the same with a control edit (a random direction, the same size)
is the reference; the blank-image variants do both again with the pictures replaced by one grey one. The thresholds of
the branch (high / low / flat) are those of the config and were fixed before any number existed.
"""
from __future__ import annotations

import numpy as np

from affordance_vla.analysis.edit_effect import bootstrap, edit_effect, pooled

DEMO, REAL, CTRL0, CTRL1, NOPLAN, BLANK_DEMO, BLANK_REAL, BLANK_CTRL0 = range(8)


def effects(pred: np.ndarray, label_change: np.ndarray, mask: np.ndarray, before: int, after: int, edit: int) -> list:
    """Edit effects of `pred[:, before] -> pred[:, after]` against the label change of edit column `edit`."""
    return [edit_effect(pred[i, before], pred[i, after], label_change=label_change[i, edit], mask=mask[i, edit])
            for i in range(len(pred))]


def gain_summary(pred: np.ndarray, label_change: np.ndarray, mask: np.ndarray, episodes: list, n_boot: int,
                 seed: int) -> dict:
    """Real-alternative and control gain (with the difference and intervals) and the blank-image versions."""
    real = effects(pred, label_change, mask, DEMO, REAL, 0)
    ctrl = effects(pred, label_change, mask, DEMO, CTRL0, 1) + effects(pred, label_change, mask, DEMO, CTRL1, 2)
    groups = list(episodes) * 2
    out = {"real_vs_control": bootstrap(real + real, groups, n_boot, seed, controls=ctrl)}
    out["real"] = bootstrap(real, episodes, n_boot, seed)
    out["control"] = bootstrap(ctrl, groups, n_boot, seed)
    blank_real = effects(pred, label_change, mask, BLANK_DEMO, BLANK_REAL, 0)
    blank_ctrl = effects(pred, label_change, mask, BLANK_DEMO, BLANK_CTRL0, 1)
    out["blank_real"] = bootstrap(blank_real, episodes, n_boot, seed, controls=blank_ctrl)
    return out


def fit_and_shift(pred: np.ndarray, chunk: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """How well the checkpoint reproduces the demonstrated chunks (mean absolute error on the label's entries), and
    how large the plan edits and the removal of the plan move its output (mean L2 norm of the change, label entries)."""
    keep = mask[:, 0]
    err = np.abs(pred[:, DEMO] - chunk)[keep].mean()

    def move(a: int, b: int) -> float:
        return float(np.mean([np.linalg.norm((pred[i, b] - pred[i, a])[keep[i]]) for i in range(len(pred))]))

    return {"demo_mae": float(err), "move_real": move(DEMO, REAL), "move_control": move(DEMO, CTRL0),
            "move_no_plan": move(DEMO, NOPLAN), "move_blank": move(DEMO, BLANK_DEMO)}


def by_task(pred: np.ndarray, label_change: np.ndarray, mask: np.ndarray, tasks: list[str]) -> dict[str, dict]:
    """Pooled real-edit gain and cosine per task (no intervals: a handful of snapshots each)."""
    real = effects(pred, label_change, mask, DEMO, REAL, 0)
    ctrl = effects(pred, label_change, mask, DEMO, CTRL0, 1)
    return {t: {"real": pooled([e for e, name in zip(real, tasks) if name == t]),
                "control": pooled([e for e, name in zip(ctrl, tasks) if name == t])} for t in sorted(set(tasks))}


def branch(gamma_12k: float, gamma_4k: float | None, high: float, low: float, flat_rise: float) -> str:
    """The pre-registered reading of the gain at the last step: high (>= high), low and flat (< low, rise from the first
    step < flat_rise), low but rising, or in between (reported only; the P0 probe needs its own approval)."""
    if np.isnan(gamma_12k):
        return "undefined"
    if gamma_12k >= high:
        return "high"
    if gamma_12k < low:
        if gamma_4k is None or np.isnan(gamma_4k):
            return "low (no 4k checkpoint to judge the rise)"
        return "low and flat" if gamma_12k - gamma_4k < flat_rise else "low but rising"
    return "in between"
