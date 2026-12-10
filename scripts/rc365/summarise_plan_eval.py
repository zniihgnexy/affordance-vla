"""Tables of the AFFO-20 evaluation from the finished runs (CPU; seconds).

  python scripts/rc365/summarise_plan_eval.py --model R0=affo20_R0 --model R2=affo20_R2 \
      --out $W/runs/rc365_plan/eval_tables

A model `NAME=RUN` reads `$W/runs/robocasa365_eval/RUN_plan_A/episodes.jsonl` (condition A, true and moved plan) and
`RUN_plan_B/episodes.jsonl` (condition B, true plan). Writes `follow.md/json` (does the action follow the plan) and
`success.md/json` (success by task and condition, paired between models), and prints them.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from affordance_vla.analysis.rc365_plan_eval import compare, follow_cells, success_outcomes, success_rates

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
EVAL = W / "runs/robocasa365_eval"


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def cell(rate: dict | None) -> str:
    return "-" if not rate or not rate["n"] else f"{rate['wins']}/{rate['n']}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", action="append", required=True, metavar="NAME=RUN")
    parser.add_argument("--out", type=Path, default=W / "runs/rc365_plan/eval_tables")
    args = parser.parse_args()
    runs = dict(item.split("=", 1) for item in args.model)
    rows = {name: {c: read(EVAL / f"{run}_plan_{c}" / "episodes.jsonl") for c in "AB"} for name, run in runs.items()}
    follow = {name: follow_cells(r["A"]) for name, r in rows.items()}
    success = {name: {c: success_rates(success_outcomes(r[c])) for c in "AB"} for name, r in rows.items()}
    paired = {}
    names = list(runs)
    for i, first in enumerate(names):
        for second in names[i + 1:]:
            for c in "AB":
                one, other = success_outcomes(rows[first][c]), success_outcomes(rows[second][c])
                paired[f"{first} vs {second} ({c})"] = compare(one, other)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "follow.json").write_text(json.dumps(follow, indent=1))
    (args.out / "success.json").write_text(json.dumps({"rates": success, "paired": paired}, indent=1))
    tasks = sorted({t for f in follow.values() for t in f})
    lines = ["| task | model | true plan: reached true | moved plan: reached moved | moved plan: went to true "
             "| chance: reached moved |", "| --- | --- | --- | --- | --- | --- |"]
    for task in tasks:
        for name in names:
            c = follow[name].get(task, {})
            lines.append(f"| {task} | {name} | {cell(c.get('true_reached'))} | {cell(c.get('moved_reached'))} | "
                         f"{cell(c.get('moved_went_true'))} | {cell(c.get('chance_moved'))} |")
    lines += ["", "| task | " + " | ".join(f"{n} A | {n} B" for n in names) + " |",
              "| --- |" + " --- |" * (2 * len(names))]
    for task in sorted({t for s in success.values() for c in s.values() for t in c}):
        cells = [cell(success[n][c].get(task)) for n in names for c in "AB"]
        lines.append(f"| {task} | " + " | ".join(cells) + " |")
    (args.out / "tables.md").write_text("\n".join(lines))
    print("\n".join(lines))
    for key, value in paired.items():
        print(key, {k: value[k] for k in ("both", "only_first", "only_second", "neither", "p")})


if __name__ == "__main__":
    main()
