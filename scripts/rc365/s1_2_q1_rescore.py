"""AFFO-53 Q1: re-score the AFFO-20 plan-following evaluation from its logs, all episodes in the denominator (CPU).

Reads `$W/runs/robocasa365_eval/<model>_plan_{A,B}/episodes.jsonl` (AFFO-20, not changed) and the planned contacts of
`s1_2_q1_contacts.py`; writes under `rescore.out`: `q1_summary.json` (every number, with bootstrap intervals),
`q1_tables.md`, `q1_pairs.csv` (one row per moved/true pair), `q1_episodes.csv`, `q1_old_scoring.json` (AFFO-20's own
counts recomputed from the same records: the check that this reads the same data), and the resolved config + commit.

  /data/xinyizheng/envs/starvla/bin/python scripts/rc365/s1_2_q1_rescore.py --config configs/s1_2/q1.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from affordance_vla.analysis import plan_follow_tables as tables  # noqa: E402
from affordance_vla.analysis.plan_follow_rescore import (  # noqa: E402
    difference_of_means,
    episode_metrics,
    summarise_model,
)
from affordance_vla.config import load_config, resolved  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_contacts(folder: Path) -> dict[tuple, dict]:
    out = {}
    for path in sorted(folder.glob("contacts_*.jsonl")):
        for row in read_rows(path):
            out[(row["task"], row["condition"], row["index"])] = row
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    c = cfg["rescore"]
    out = W / c["out"]
    out.mkdir(parents=True, exist_ok=True)
    contacts = read_contacts(W / c["contacts"])
    radii, n_boot, seed = c["radii_m"], c["n_boot"], c["seed"]
    records = {cond: {m: read_rows(W / c["eval_root"] / f"{run}_plan_{cond}" / "episodes.jsonl")
                      for m, run in c["models"].items()} for cond in ("A", "B")}
    missing = sorted({(r["task"], r["condition"], r["index"]) for rows in records["A"].values() for r in rows}
                     - set(contacts))
    if missing:
        raise SystemExit(f"{len(missing)} episodes have no contact (run s1_2_q1_contacts.py first), e.g. {missing[:3]}")
    summary = {"A": {m: summarise_model(rows, contacts, radii, c["shift_m"], n_boot, seed)
                     for m, rows in records["A"].items()},
               "B": {m: summarise_model(rows, contacts, radii, c["shift_m"], n_boot, seed)
                     for m, rows in records["B"].items()}}
    pair_f = {m: {k: p["f"] for k, p in s["pairs"].items()} for m, s in summary["A"].items() if "pairs" in s}
    summary["f_difference_to_R1"] = {m: difference_of_means(pair_f[m], pair_f["R1"], n_boot, seed)
                                     for m in pair_f if m != "R1" and "R1" in pair_f}
    old = tables.old_scoring({m: rows for m, rows in records["A"].items()})
    (out / "q1_old_scoring.json").write_text(json.dumps(old, indent=1))
    pairs = [{"model": m, "task": k[0], "condition": k[1], "index": k[2], **p}
             for m, s in summary["A"].items() for k, p in s.get("pairs", {}).items()]
    episodes = [{"model": m, "condition": cond, **episode_metrics(
        r, np.array(contacts[(r["task"], r["condition"], r["index"])]["contact"]),
        np.array(contacts[(r["task"], r["condition"], r["index"])]["shift"]), radii)}
        for cond in ("A", "B") for m, rows in records[cond].items() for r in rows]
    write_csv(out / "q1_pairs.csv", pairs)
    write_csv(out / "q1_episodes.csv", episodes)
    for cond in summary.values():
        for s in cond.values():
            s.pop("pairs", None)  # per-pair numbers are in q1_pairs.csv
    summary["config"] = resolved(cfg, args.config, args.set, REPO)["_source"]
    (out / "q1_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    (out / "q1_config_resolved.json").write_text(json.dumps(resolved(cfg, args.config, args.set, REPO), indent=1))
    models = summary["A"]
    text = ["# Q1: AFFO-20 re-scored, every episode in the denominator (condition A: seen kitchens and objects)\n"]
    for radius in (int(round(r * 100)) for r in radii):
        text += [f"\n## Given the moved plan, followed = first event within {radius} cm of the moved contact\n",
                 tables.outcome_table(models, radius, "moved")]
    for radius in (int(round(r * 100)) for r in radii):
        text += [f"\n## Given the true plan, followed = first event within {radius} cm of the true contact\n",
                 tables.outcome_table(models, radius, "true")]
    task_names = sorted(models["R1"]["given"]["true"]["tasks"])
    text += ["\n## Paired displacement f (moved run minus true run, along the shift, in units of 10 cm)\n",
             tables.f_table(models), "\n## f by task\n", tables.f_table(models, task_names)]
    text += ["\n## f of each model minus R1 (the model that ignores the plan), paired by scene\n"]
    text += [f"- {m}: {tables.num(d)}\n" for m, d in summary["f_difference_to_R1"].items()]
    text += ["\n## Condition B (unseen object instances), true plan only\n"] + [
        tables.outcome_table(summary["B"], int(round(r * 100)), "true") for r in radii]
    (out / "q1_tables.md").write_text("".join(text))
    print("".join(text[:4]))
    print("written to", out)


if __name__ == "__main__":
    main()
