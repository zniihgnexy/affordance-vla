"""Re-score of the AFFO-20 plan-following evaluation (AFFO-53, Q1): every episode in the denominator, paired f.

AFFO-20 scored only the first interaction, and only for episodes that had one (`plan.first_event`); an episode without
a first event dropped out of the denominator. Here every episode counts. Inputs per episode: its record (`trace`:
every 8 environment steps `[step, x, y, z, gripper]`, the gripper position relative to the base; `plan`: the first
event and the distances to the true and the moved contact at that moment) and, from
`scripts/rc365/s1_2_q1_contacts.py`, the true contact and the shift the moved plan would apply (base frame, metres).
Only numpy is used.

Per episode (`episode_metrics`), with `target` = the contact the policy was given:
  outcome     followed (first event within r of the target) / original (given a moved plan: within r of the true
              contact) / elsewhere (an event, neither) / none (no event: no grasp close, no handle or knob touch)
  closest     the smallest distance of the trace to the target, the true and the moved contact (the trace has one
              point per 8 steps, about 8 cm of travel at full speed, so this is an upper bound of the real minimum)
  stall       the arm stopped (AFFO-16's rule: < 10 cm of path over the last 40 % of the trace): where it ended, and
              its distance to the true and the moved contact
Per pair (same model, task, condition, index; one run given the true plan, one the moved plan, same scene and seed):
  f           (eef_moved_run - eef_true_run) . u / 10 cm at the query of the true run's first event, u = the unit
              shift; f_peak is its largest value up to then, f_final its value at the last common query. f = 1: the
              gripper moved by the full shift; f = 0: the plan made no difference.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from affordance_vla.analysis.rc365_failures import LATE_FRACTION, STALL_PATH

QUERY_STEPS = 8  # environment steps between two trace points
OUTCOMES = ("followed", "original", "elsewhere", "none")


def _trace(row: dict) -> np.ndarray:
    return np.asarray(row["trace"], dtype=float)


def stalled(xyz: np.ndarray) -> bool:
    """The gripper's path over the last LATE_FRACTION of the trace is shorter than STALL_PATH (rc365_failures)."""
    late = xyz[int(len(xyz) * LATE_FRACTION):]
    return len(late) > 1 and float(np.linalg.norm(np.diff(late, axis=0), axis=1).sum()) < STALL_PATH


def _outcome(plan: dict, given: str, radius: float) -> str:
    """followed / original / elsewhere / none for one run (see the module docstring)."""
    if plan["first_event"] is None:
        return "none"
    if given == "true":
        return "followed" if plan["distance_to_true"] <= radius else "elsewhere"
    if plan["distance_to_moved"] <= radius:
        return "followed"
    return "original" if plan["distance_to_true"] <= radius else "elsewhere"


def episode_metrics(row: dict, contact_true: np.ndarray, shift: np.ndarray, radii: Sequence[float]) -> dict:
    """The per-episode numbers; `shift` is the moved plan's shift of this scene (drawn from the seed, also for a run
    given the true plan: where the moved plan would have pointed)."""
    plan, given = row["plan"], row["plan_given"]
    true_c = np.asarray(contact_true, dtype=float)
    moved_c = true_c + np.asarray(shift, dtype=float)
    target = moved_c if given == "moved" else true_c
    xyz = _trace(row)[:, 1:4]
    event = plan["first_event"] is not None
    gap_target = plan["distance_to_moved"] if given == "moved" else plan["distance_to_true"]  # None: no event
    out = {"task": row["task"], "condition": row["condition"], "index": row["index"], "given": given,
           "success": bool(row["success"]), "event": event, "event_step": plan["first_event_step"],
           "first_part_is_target": plan.get("first_part_is_target")}
    for r in radii:
        out[f"outcome_{int(round(r * 100))}"] = _outcome(plan, given, r)
    out["closest_target"] = float(np.linalg.norm(xyz - target, axis=1).min())
    out["closest_true"] = float(np.linalg.norm(xyz - true_c, axis=1).min())
    out["closest_moved"] = float(np.linalg.norm(xyz - moved_c, axis=1).min())
    out["event_gap_target"] = None if gap_target is None else float(gap_target)
    out["event_gap_true"] = plan["distance_to_true"]
    out["event_gap_moved"] = plan["distance_to_moved"]
    final = xyz[-1]
    unit = np.asarray(shift, dtype=float) / max(float(np.linalg.norm(shift)), 1e-9)
    out["stalled"] = stalled(xyz)
    out["final_to_true"] = float(np.linalg.norm(final - true_c))
    out["final_to_moved"] = float(np.linalg.norm(final - moved_c))
    out["final_along_shift"] = float((final - true_c) @ unit)  # metres along the shift direction from the true contact
    out["steps"] = int(row["steps"])
    return out


def paired_displacement(true_row: dict, moved_row: dict, shift: np.ndarray, shift_m: float, ref_query: int) -> dict:
    """f at query `ref_query` (clipped to the shorter trace), its peak up to there and its value at the last common
    query. `ref_query` is the trace index of the true run's first event (or a fallback, see `reference_queries`)."""
    a, b = _trace(true_row)[:, 1:4], _trace(moved_row)[:, 1:4]
    n = min(len(a), len(b))
    unit = np.asarray(shift, dtype=float) / max(float(np.linalg.norm(shift)), 1e-9)
    along = ((b[:n] - a[:n]) @ unit) / shift_m
    k = int(min(max(ref_query, 0), n - 1))
    return {"f": float(along[k]), "f_peak": float(along[:k + 1].max()), "f_final": float(along[-1]), "query": k,
            "common_queries": int(n)}


def reference_queries(true_rows: Sequence[dict]) -> dict[tuple, int]:
    """The trace index of each true-plan run's first event; a run without one gets the median of the same task's
    runs that have one (then of all runs of the model): the same comparison time, without dropping the pair."""
    def query(row: dict) -> int | None:
        step = row["plan"]["first_event_step"]
        return None if step is None else int(round(step / QUERY_STEPS))

    by_task: dict[str, list[int]] = defaultdict(list)
    for row in true_rows:
        if (q := query(row)) is not None:
            by_task[row["task"]].append(q)
    every = [q for qs in by_task.values() for q in qs]
    overall = int(np.median(every)) if every else 0
    out = {}
    for row in true_rows:
        q = query(row)
        if q is None:
            q = int(np.median(by_task[row["task"]])) if by_task[row["task"]] else overall
        out[(row["task"], row["condition"], row["index"])] = q
    return out


def bootstrap_mean(values: Sequence[float], n_boot: int, seed: int, level: float = 0.95) -> dict[str, float]:
    """Mean (and median) with a percentile interval of the mean (episodes resampled); None and nan are dropped."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return {"mean": float("nan"), "median": float("nan"), "low": float("nan"), "high": float("nan"), "n": 0}
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return {"mean": float(v.mean()), "median": float(np.median(v)),
            "low": float(np.percentile(means, 100 * (1 - level) / 2)),
            "high": float(np.percentile(means, 100 * (1 + level) / 2)), "n": int(len(v))}


def bootstrap_share(flags: Sequence[bool], n_boot: int, seed: int, level: float = 0.95) -> dict[str, float]:
    """A share (e.g. the follow rate over all episodes) with a percentile interval."""
    out = bootstrap_mean([float(f) for f in flags], n_boot, seed, level)
    return {"share": out["mean"], "low": out["low"], "high": out["high"], "n": out["n"],
            "k": int(sum(bool(f) for f in flags))}


def difference_of_means(a: dict[tuple, float], b: dict[tuple, float], n_boot: int, seed: int) -> dict[str, float]:
    """Mean of a - b over the keys both have (paired by scene), with a percentile interval."""
    keys = sorted(set(a) & set(b))
    return bootstrap_mean([a[k] - b[k] for k in keys], n_boot, seed)


def summarise_model(rows: Sequence[dict], contacts: dict[tuple, dict], radii: Sequence[float], shift_m: float,
                    n_boot: int, seed: int) -> dict:
    """All numbers of one model: per `given` (and per task), plus the paired f when it has both runs."""
    per_episode = []
    for row in rows:
        key = (row["task"], row["condition"], row["index"])
        per_episode.append(episode_metrics(row, np.array(contacts[key]["contact"]), np.array(contacts[key]["shift"]),
                                           radii))
    out: dict = {"episodes": len(per_episode), "given": {}}
    for given in sorted({m["given"] for m in per_episode}):
        group = [m for m in per_episode if m["given"] == given]
        out["given"][given] = {"all": _cell(group, radii, n_boot, seed),
                               "tasks": {t: _cell([m for m in group if m["task"] == t], radii, n_boot, seed)
                                         for t in sorted({m["task"] for m in group})}}
    by_given = {g: {(r["task"], r["condition"], r["index"]): r for r in rows if r["plan_given"] == g}
                for g in ("true", "moved")}
    if by_given["true"] and by_given["moved"]:
        refs = reference_queries(list(by_given["true"].values()))
        pairs = {}
        for key in sorted(set(by_given["true"]) & set(by_given["moved"])):
            shift = np.array(contacts[key]["shift"])
            pairs[key] = paired_displacement(by_given["true"][key], by_given["moved"][key], shift, shift_m, refs[key])
        out["pairs"] = pairs
        out["f"] = {"all": _f_cell(list(pairs.values()), n_boot, seed),
                    "tasks": {t: _f_cell([p for k, p in pairs.items() if k[0] == t], n_boot, seed)
                              for t in sorted({k[0] for k in pairs})}}
    return out


def _cell(group: Sequence[dict], radii: Sequence[float], n_boot: int, seed: int) -> dict:
    cell: dict = {"n": len(group), "event_rate": float(np.mean([m["event"] for m in group])) if group else float("nan")}
    for r in radii:
        name = f"outcome_{int(round(r * 100))}"
        counts = {o: sum(m[name] == o for m in group) for o in OUTCOMES}
        cell[name] = {"counts": counts,
                      "followed": bootstrap_share([m[name] == "followed" for m in group], n_boot, seed)}
    for key in ("closest_target", "closest_true", "closest_moved", "final_to_true", "final_to_moved",
                "final_along_shift"):
        values = [m[key] for m in group]
        cell[key] = {"median": float(np.median(values)) if values else float("nan"),
                     "q25": float(np.percentile(values, 25)) if values else float("nan"),
                     "q75": float(np.percentile(values, 75)) if values else float("nan")}
    cell["stalled"] = bootstrap_share([m["stalled"] for m in group], n_boot, seed)
    cell["success"] = bootstrap_share([m["success"] for m in group], n_boot, seed)
    return cell


def _f_cell(pairs: Sequence[dict], n_boot: int, seed: int) -> dict:
    return {"f": bootstrap_mean([p["f"] for p in pairs], n_boot, seed),
            "f_peak": bootstrap_mean([p["f_peak"] for p in pairs], n_boot, seed),
            "f_final": bootstrap_mean([p["f_final"] for p in pairs], n_boot, seed),
            "share_f_ge_half": bootstrap_share([p["f"] >= 0.5 for p in pairs], n_boot, seed)}
