"""Do the paired episodes of a cell really share the seen cell's kitchen? (AFFO-62, found after the evaluation)

RoboCasa re-draws layout and style (and so the object) when an object does not fit its placement; a bigger or longer
variant can trigger that where the seen object did not, so the same seed then gives another kitchen. `episodes.jsonl`
records `layout_id` and `style_id` of every episode. An episode of a cell is *kitchen-matched* when its layout and style
equal those of the seen cell's episode with the same index (the object itself differs by design). `matched_summary`
repeats the paired drop on the matched indices only.
"""
from __future__ import annotations

from typing import Any

from affordance_vla.analysis.s4_0_stats import cell_rate, paired_drop


def _key(row: dict) -> tuple:
    return row.get("layout_id"), row.get("style_id")


def matched_indices(rows: list[dict], seen: str, cell: str) -> set[int]:
    """Indices at which `cell` has the seen cell's layout and style."""
    by = {(r["condition"], r["index"]): r for r in rows}
    out = set()
    for (label, index), row in by.items():
        other = by.get((seen, index))
        if label != cell or other is None or _key(row) != _key(other):
            continue
        out.add(index)
    return out


def kitchen_differs(rows: list[dict], labels_by_platform: dict[str, list[str]]) -> set[tuple[str, int]]:
    """{(cell, index)} of the non-seen episodes whose layout or style is not the seen cell's."""
    out = set()
    for labels in labels_by_platform.values():
        for cell in labels[1:]:
            keep = matched_indices(rows, labels[0], cell)
            out |= {(cell, r["index"]) for r in rows if r["condition"] == cell and r["index"] not in keep}
    return out


def matched_summary(rows: list[dict], labels_by_platform: dict[str, list[str]]) -> dict[str, Any]:
    """Per non-seen cell: matched episodes, rates and paired drop on them (seen cut to the same indices)."""
    out: dict[str, Any] = {}
    for labels in labels_by_platform.values():
        seen = labels[0]
        for cell in labels[1:]:
            keep = matched_indices(rows, seen, cell)
            subset = [r for r in rows if r["condition"] in (seen, cell) and r["index"] in keep]
            out[cell] = {"matched": len(keep), "of": sum(1 for r in rows if r["condition"] == cell),
                         "seen": cell_rate(subset, seen), "cell": cell_rate(subset, cell),
                         "vs_seen": paired_drop(subset, seen, cell)}
    return out


def markdown(summary: dict[str, Any]) -> str:
    lines = ["| cell | kitchen-matched episodes | seen (matched) | cell (matched) "
             "| drop vs seen (paired, bootstrap 95 %) |", "|---|---|---|---|---|"]
    for cell, e in summary.items():
        p = e["vs_seen"]
        lo, hi = (p["ci95"] if p.get("pairs") else (0, 0))
        drop = f"{p['drop'] * 100:+.1f} pt ({lo * 100:+.1f} .. {hi * 100:+.1f})" if p.get("pairs") else "-"
        lines.append(f"| {cell} | {e['matched']}/{e['of']} | {e['seen']['wins']}/{e['seen']['n']} | "
                     f"{e['cell']['wins']}/{e['cell']['n']} | {drop} |")
    return "\n".join(lines)
