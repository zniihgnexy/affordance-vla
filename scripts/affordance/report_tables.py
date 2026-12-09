"""S1-1: the round-trip tables as Markdown and CSV, from <run>/roundtrip_v1/tables.json (no simulator needed).

Writes into --out: parts.md (one row per part type), objects.md (the object categories with most samples, plus the
aggregate), objects_all_categories.csv (every object category), splits.md (seen / unseen kitchen / unseen instance /
unseen both) and views_subsets.md (all samples vs. the contact seen in at least one / both views). Subset `on1` is the
default: samples where the true contact projects inside the target in at least one of the two views.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from affordance_vla.affordance.tables import summarise

COLUMNS = (  # header, variant, field
    ("n", "pixel", "n"),
    ("decoded", "pixel", "decoded"),
    ("hit@1cm", "pixel", "hit@1cm"),
    ("hit@2cm", "pixel", "hit@2cm"),
    ("hit@3cm", "pixel", "hit@3cm"),
    ("contact cm (pixel)", "pixel", "contact cm med"),
    ("closing deg (pixel, 2D+depth)", "pixel", "closing deg med"),
    ("closing deg (pixel, +3D layer)", "pixel_3d", "closing deg med"),
    ("approach deg (pixel, 2D+depth)", "pixel", "approach deg med"),
    ("contact cm (16px)", "patch16", "contact cm med"),
    ("contact cm (16px+offset)", "patch16_offset", "contact cm med"),
    ("closing deg (16px+offset)", "patch16_offset", "closing deg med"),
    ("recall", "pixel", "recall"),
)


def cell(tables: dict, variant: str, subset: str, group: str, field: str):
    return tables.get(f"{variant}|{subset}|{group}", {}).get(field)


def fmt(v) -> str:
    if v is None:
        return "-"
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def _coerce(v: str):
    if v == "":
        return None
    if v in ("True", "False"):
        return v == "True"
    try:
        return float(v)
    except ValueError:
        return v


def aggregate(rows: list[dict], subset: str, is_object: bool) -> list:
    """The row over every part sample, or every object sample (subset on1/on2/all as in tables.json)."""
    need = {"all": 0, "on1": 1, "on2": 2}[subset]
    out: list = ["all objects" if is_object else "all parts"]
    for _, variant, field in COLUMNS:
        sel = [
            r
            for r in rows
            if r["variant"] == variant
            and r["category"].startswith("object:") == is_object
            and (r["views_on_target"] or 0) >= need
        ]
        out.append(summarise(sel).get(field))
    return out


def table(tables: dict, subset: str, groups: list[tuple[str, str]]) -> list[list]:
    return [[label] + [cell(tables, v, subset, g, f) for _, v, f in COLUMNS] for label, g in groups]


def markdown(rows: list[list]) -> str:
    head = ["", *[h for h, _, _ in COLUMNS]]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join([str(r[0])] + [fmt(v) for v in r[1:]]) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--objects", type=int, default=12)
    args = ap.parse_args()
    tables = json.loads((Path(args.run) / "roundtrip_v1" / "tables.json").read_text())
    with open(Path(args.run) / "roundtrip_v1" / "rows.csv", newline="") as f:
        rows = [{k: _coerce(v) for k, v in r.items()} for r in csv.DictReader(f)]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cats = sorted(k.split("=", 1)[1] for k in tables if k.startswith("pixel|all|category="))
    parts = [c for c in cats if not c.startswith("object:")]
    objects = [c for c in cats if c.startswith("object:")]
    objects.sort(key=lambda c: -tables[f"pixel|all|category={c}"]["n"])
    part_rows = table(tables, "on1", [(c, f"category={c}") for c in parts]) + [aggregate(rows, "on1", False)]
    (out / "parts.md").write_text(markdown(part_rows))
    top = [(c, f"category={c}") for c in objects[: args.objects]]
    (out / "objects.md").write_text(markdown(table(tables, "on1", top) + [aggregate(rows, "on1", True)]))
    with open(out / "objects_all_categories.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["category", "subset", *[h for h, _, _ in COLUMNS]])
        for c in objects:
            for subset in ("on1", "all"):
                w.writerow([c, subset, *table(tables, subset, [(c, f"category={c}")])[0][1:]])
    splits = ("seen", "unseen_kitchen", "unseen_instance", "unseen_both")
    (out / "splits.md").write_text(markdown(table(tables, "on1", [(s, f"split={s}") for s in splits])))
    rows = [[s] + [cell(tables, v, s, "all", f) for _, v, f in COLUMNS] for s in ("all", "on1", "on2")]
    (out / "views_subsets.md").write_text(markdown(rows))
    print("wrote", out)


if __name__ == "__main__":
    main()
