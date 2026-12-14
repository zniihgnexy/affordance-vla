"""The S5-4 numbers (AFFO-73): K-Pred-Reg next to AFFO-66's four groups. Standard library only.

PRE-REGISTERED (committed before the first evaluation job of the K-Pred-Reg group started in the queue's status.tsv). After that,
additions only. Every rule is AFFO-66's (`s5_1_stats.py`, unchanged: its docstring is the rule text); this file only applies those rules
to the new group, so that K-Pred-Reg and K-Pred (the 2D head) are measured by the same code, on the same seeds, with the same bootstrap
(10000 draws, seed 20261210).

Method. Rows are the episode records of `<eval>/<group>/episodes.jsonl` of AFFO-66 (C0, I-GT, K-GT, K-Pred: not rerun) and of this
issue (K-Pred-Reg). `view(rows)` gives the rows as AFFO-66's code reads them with K-Pred-Reg standing where K-Pred stood: the
2D head's rows are left out and K-Pred-Reg's rows are labelled `K-Pred`; every function of `s5_1_stats` that is about "the map's record"
(contact error, pick class, attribution, retained gain) is then computed for K-Pred-Reg by the unchanged code. Statistics of the 2D head
are the same functions on the rows as they are.

Report (issue section 3):
* rates: successes per (group, cell) for the five groups;
* retained gain on `M_tall_thin` (and `M_seen`): (K-Pred-x - C0) / (K-GT - C0) with the bootstrap interval, for x = 2D head and x = Reg,
  undefined (written so) when K-GT - C0 <= 0; AFFO-61's line is 0.5; also the paired differences Reg - C0, Reg - K-GT, Reg - K-Pred;
* per group and cell: the start-of-episode pick (hit <= 3 cm / position off 3-10 cm / wrong target > 10 cm / nothing decoded), the contact
  error on the handle's true point, the first-event approach and closing errors (`first_event_pose`), the failure attribution (4 classes);
* episode selection for the review pack: the rule of `s5_1_stats.select_episodes` over the groups C0, K-GT, K-Pred, K-Pred-Reg.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from affordance_vla.analysis import s5_1_stats as st

NEW = "K-Pred-Reg"
OLD = "K-Pred"
GROUPS = (*st.GROUPS, NEW)
SELECT_GROUPS = ("C0", "K-GT", OLD, NEW)
CELLS = (st.SEEN_CELL, st.MAIN_CELL)

Rows = Sequence[dict]


def view(rows: Rows, group: str = NEW) -> list[dict]:
    """`rows` with `group` relabelled `K-Pred` and the original `K-Pred` rows left out (see the module doc)."""
    return [{**r, "group": OLD} if r.get("group") == group else r for r in rows if r.get("group") != OLD or group == OLD]


def retained(rows: Rows, group: str, cell: str) -> dict[str, Any]:
    return st.retained_gain(view(rows, group), OLD, "K-GT", "C0", cell)


def table(rows: Rows, cells: Sequence[str] = CELLS) -> dict[str, Any]:
    """The main table: successes of every group in every cell."""
    return {g: {c: st.rate(rows, g, c) for c in cells} for g in GROUPS}


def per_group(rows: Rows, group: str, cell: str) -> dict[str, Any]:
    """Pick, errors and attribution of one group's episodes in a cell. `C0`, `I-GT`, `K-GT` have no pick (they are given the truth)."""
    mine = view(rows, group) if group in (OLD, NEW) else list(rows)
    name = OLD if group in (OLD, NEW) else group
    out = {"errors": st.errors(mine, name, cell), "attribution": st.attribution(mine, name, cell)}
    if name == OLD:
        out["pick"] = st.pick_table(mine, cell)
    return out


def paired(rows: Rows, cell: str) -> dict[str, Any]:
    pairs = ((NEW, "C0"), (NEW, "K-GT"), (NEW, OLD), (OLD, "C0"), (OLD, "K-GT"), ("K-GT", "C0"))
    return {f"{a}-{b}": st.paired_difference(rows, a, b, cell) for a, b in pairs}


def summary(rows: Rows) -> dict[str, Any]:
    """Everything of issue section 3, from the rows alone."""
    return {"rates": table(rows),
            "paired": {c: paired(rows, c) for c in CELLS},
            "retained": {c: {g: retained(rows, g, c) for g in (OLD, NEW)} for c in CELLS},
            "groups": {g: {c: per_group(rows, g, c) for c in CELLS} for g in GROUPS},
            "selection": {c: st.select_episodes(rows, c, SELECT_GROUPS) for c in CELLS},
            "bootstrap": {"resamples": st.BOOTSTRAPS, "seed": st.BOOTSTRAP_SEED, "pass_retain": st.PASS_RETAIN}}
