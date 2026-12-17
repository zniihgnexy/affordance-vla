"""Tables of the AFFO-20 evaluation: does the action follow the plan, and does a right plan raise the success rate.

Rows are the episode records of `scripts/rc365/eval_client.py` run with a plan (`plan_given`, `plan` per episode). Pure
Python; the success part reuses `rc365_stats.wilson` and `rc365_paired`.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence

from affordance_vla.analysis import rc365_paired as paired
from affordance_vla.analysis.rc365_stats import wilson


def _rate(wins: int, n: int) -> dict:
    low, high = wilson(wins, n)
    return {"wins": wins, "n": n, "rate": wins / n if n else None, "low": low, "high": high}


def follow_cells(rows: Iterable[dict]) -> dict[str, dict[str, dict]]:
    """{task: {measure: rate}} over the episodes of one model (a run's rows, both `plan_given` values).

    Measures, each over the episodes that had a first event (the gripper closed, or touched a part); `episodes` counts
    all episodes by the plan they were given:
    - `true_reached`: given the true plan, the gripper was within 3 cm of the true contact at the first event;
    - `moved_reached`: given the moved plan, within 3 cm of the moved contact;
    - `moved_went_true`: given the moved plan, within 3 cm of the true contact (the plan was ignored);
    - `chance_moved`: given the true plan (or none), within 3 cm of the moved contact the episode WOULD have been given;
    - `target_part`: part tasks, the first part touched was a target handle or knob.
    """
    found: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    episodes: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        plan, task, given = row.get("plan"), row["task"], row.get("plan_given")
        if plan is None:
            continue
        episodes[task][given] += 1
        if plan["reached_true"] is None:
            continue
        if given == "true":
            found[task]["true_reached"].append(plan["reached_true"])
            found[task]["chance_moved"].append(plan["reached_moved"])
        else:
            found[task]["moved_reached"].append(plan["reached_moved"])
            found[task]["moved_went_true"].append(plan["reached_true"])
        if plan["first_part_is_target"] is not None:
            found[task]["target_part"].append(bool(plan["first_part_is_target"]))
    out = {}
    for task, measures in found.items():
        out[task] = {name: _rate(sum(v), len(v)) for name, v in measures.items()}
        out[task]["episodes"] = dict(episodes[task])
    return out


def success_outcomes(rows: Sequence[dict], given: str | None = "true") -> dict[paired.Key, bool]:
    """{(task, index): success} of a run's episodes that were given plan `given` (None: rows without a plan)."""
    return paired.outcomes([r for r in rows if r.get("plan_given") == given])


def success_rates(outcomes: dict[paired.Key, bool]) -> dict[str, dict]:
    """{task or 'all': rate with Wilson interval} of {(task, index): success}."""
    by_task: dict[str, list[bool]] = defaultdict(list)
    for (task, _), ok in outcomes.items():
        by_task[task].append(ok)
    rates = {task: _rate(sum(v), len(v)) for task, v in sorted(by_task.items())}
    everything = [ok for v in by_task.values() for ok in v]
    return {**rates, "all": _rate(sum(everything), len(everything))}


def compare(first: dict[paired.Key, bool], second: dict[paired.Key, bool]) -> dict:
    """Paired comparison of two models on the same (task, index) episodes: counts, sign-test p, difference."""
    counts = paired.paired_counts(first, second)
    n = sum(counts.values())
    only_a, only_b = counts["only_first"], counts["only_second"]
    return {**counts, "n": n, "p": paired.sign_test_p(only_a, only_b),
            "difference": paired.paired_difference(only_b, only_a, n) if n else None,
            "by_task": paired.paired_by_task(first, second)}
