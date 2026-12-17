"""R0 review: the table of the 80 episodes and the rule that picks the ones that are drawn in full (numpy only).

The rule is fixed before the pictures are looked at (AFFO-65; the standard of AFFO-49 comment `01a25b9e`) and is the
same code the notebook shows at its start:

- **A**: the first 4 episodes of every task by index (the seed order of `plan_eval_A`, index 0-3): 32 episodes. Index
  0-2 kept their simulator states (full strip and video), index 3 only has the start frame (static strip).
- **B**: every episode whose two plans disagree (map plan succeeded and true plan failed, or the reverse), at most
  `B_CAP` per task, by index. An episode that is in A and B counts as `A+B`.
- Everything else is only in the overview table and the thumbnail page.
"""

from __future__ import annotations

from affordance_vla.analysis.s3_2_attribution import classify

A_INDICES = 4
B_CAP = 8
STATES_INDICES = 3  # `record_states: 3` of the closed-loop run: index 0, 1, 2 of every task
CLASS_LABEL = {
    ("map_wrong", "wrong target"): "map wrong: wrong target (>10 cm)",
    ("map_wrong", "position off"): "map wrong: position off (3-10 cm)",
    ("map_wrong", "nothing decoded"): "map wrong: nothing decoded",
    ("not_followed", None): "map right, not followed",
    ("followed_failed", None): "followed, failed",
    ("success", None): "success",
}


def build_table(pred_rows: list[dict], true_rows: list[dict]) -> list[dict]:
    """One row per episode of the predicted-plan run, joined with the true-plan run of the same task and index.

    `pred_rows`: `episodes.jsonl` of `s3_2_F_4000_pred_plan`; `true_rows`: the `plan_given == "true"` rows of
    `s2_2_F_4000_plan_A`. The seeds of a pair must be equal."""
    ref = {(r["task"], r["index"]): r for r in true_rows}
    table = []
    for r in sorted(pred_rows, key=lambda r: (r["task"], r["index"])):
        mate = ref[(r["task"], r["index"])]
        if mate["seed"] != r["seed"]:
            raise ValueError(f"{r['task']} {r['index']}: seeds differ ({r['seed']} vs {mate['seed']})")
        klass, sub = classify(r)
        plan = r["plan"]
        match = plan["frame_match"]
        table.append(
            {
                "id": f"{r['task']}_{r['seed']}",
                "task": r["task"],
                "seed": r["seed"],
                "index": r["index"],
                "success_map_plan": bool(r["success"]),
                "success_true_plan": bool(mate["success"]),
                "class": klass,
                "subclass": sub,
                "class_label": CLASS_LABEL[(klass, sub)],
                "map_error_cm": None if plan.get("pred_to_true_m") is None else 100 * plan["pred_to_true_m"],
                "frame_match": bool(match["base_body"] and match["pixels"]),
                "has_states": r["index"] < STATES_INDICES,
            }
        )
    return table


def select(table: list[dict], a_indices: int = A_INDICES, b_cap: int = B_CAP) -> list[dict]:
    """The same rows with `group` ("A", "B", "A+B" or "") and `drawn`."""
    out, taken_b = [], {}
    for row in sorted(table, key=lambda r: (r["task"], r["index"])):
        is_a = row["index"] < a_indices
        disagree = row["success_map_plan"] != row["success_true_plan"]
        is_b = False
        if disagree and taken_b.get(row["task"], 0) < b_cap:
            taken_b[row["task"]] = taken_b.get(row["task"], 0) + 1
            is_b = True
        group = "A+B" if is_a and is_b else "A" if is_a else "B" if is_b else ""
        out.append(row | {"group": group, "drawn": bool(group)})
    return out


def empty_cells(table: list[dict]) -> list[str]:
    """Tasks without a success (or without a failure) of the map plan, in words, for the notebook."""
    notes = []
    for task in sorted({r["task"] for r in table}):
        rows = [r for r in table if r["task"] == task]
        won = sum(r["success_map_plan"] for r in rows)
        if won == 0:
            notes.append(f"{task}: no success with the map plan (0/{len(rows)})")
        if won == len(rows):
            notes.append(f"{task}: no failure with the map plan ({won}/{len(rows)})")
    return notes
