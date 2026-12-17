"""The rule that picks the frames of the review pages, fixed before any benchmark number was looked at (AFFO-71, S5-2).

Visualisation standard v1, section 4: every frame gets a thumbnail row; the featured pages are chosen by a script, per
cell, never by hand after seeing results. Per cell, in this order, without repeats:
  first    the first `FIRST` frames in seed (index) order;
  failed   the first `FAILED` frames, in index order, where the main method is not a hit (a failure page always exists
           if the method fails anywhere; if it never fails the cell says so);
  differ   the first `DIFFER` frames, in index order, where the main method and the reference disagree on hit / not hit.
`select` returns, per cell, the chosen frame names with the reason of each.
"""

from __future__ import annotations

FIRST, FAILED, DIFFER = 2, 2, 2


def select(names: list[str], main_cls: dict[str, str], ref_cls: dict[str, str] | None = None) -> list[dict]:
    """`names`: the frames of one cell in index order; `main_cls`, `ref_cls`: frame name -> hit / offset / wrong."""
    chosen: dict[str, str] = {}
    for name in names[:FIRST]:
        chosen.setdefault(name, "first in seed order")
    for name in [n for n in names if main_cls[n] != "hit"][:FAILED]:
        chosen.setdefault(name, f"main method failed ({main_cls[name]})")
    if ref_cls is not None:
        differ = [n for n in names if (main_cls[n] == "hit") != (ref_cls[n] == "hit")][:DIFFER]
        for name in differ:
            chosen.setdefault(name, f"methods disagree (main {main_cls[name]}, reference {ref_cls[name]})")
    return [{"name": n, "why": w} for n, w in chosen.items()]
