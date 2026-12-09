"""Write the run record of the S4-0 evaluation and recompute its numbers a second way (AFFO-62).

Reads the shared queue's status.tsv for the S4-0 jobs (start, end, exit code of each; the queue gives one card per job,
so GPU hours = hours between start and end), the evaluation folder's config.json / episodes.jsonl / summary.json, and
writes <run>/run_record.json: commit, checkpoint, seeds, jobs with GPU hours, episodes per cell, the summary, and a
check that plain-Python counts (no numpy, no bootstrap) reproduce the success counts and the paired point differences
of summary.json.
    "$RC365_PYTHON" scripts/rc365/s4_0_run_record.py --run $W/runs/rc365_category/s4_0_v1 --commit <sha>
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

QUEUE_STATUS = Path("/home/xinyizheng/vid_tokenizer/queue/status.tsv")
JOB_PREFIX = "164_s4_0_"
BUDGET_HOURS = 3.0


def jobs(status: Path, year: int) -> list[dict]:
    out = []
    for line in status.read_text().splitlines():
        parts = line.split("\t")
        if len(parts) >= 5 and parts[0].startswith(JOB_PREFIX):
            start, end = (datetime.strptime(f"{year} {p}", "%Y %m-%d %H:%M") for p in parts[2:4])
            out.append({"job": parts[0], "card": parts[1], "start": parts[2], "end": parts[3], "exit": int(parts[4]),
                        "hours": round((end - start).total_seconds() / 3600, 3)})
    return out


def recount(rows: list[dict], cells: list[str]) -> dict:
    """Success counts per cell and `seen - cell` point differences over common indices, in plain Python."""
    won = {c: {r["index"]: bool(r["success"]) for r in rows if r["condition"] == c} for c in cells}
    out = {}
    for platform in sorted({c.split("_", 1)[0] for c in cells}):
        mine = [c for c in cells if c.split("_", 1)[0] == platform]
        for c in mine:
            common = sorted(set(won[mine[0]]) & set(won[c]))
            diff = [int(won[mine[0]][i]) - int(won[c][i]) for i in common]
            out[c] = {"n": len(won[c]), "wins": sum(won[c].values()), "drop": sum(diff) / len(diff) if diff else None}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--year", type=int, default=2026)
    args = parser.parse_args()
    eval_dir = args.run / "eval"
    config = json.loads((eval_dir / "config.json").read_text())
    rows = [json.loads(x) for x in (eval_dir / "episodes.jsonl").read_text().splitlines() if x.strip()]
    summary = json.loads((eval_dir / "summary.json").read_text())
    cells = config["cells"]
    check = recount(rows, cells)
    mismatches = []
    for platform in summary["platforms"].values():
        for label, entry in platform["cells"].items():
            if (check[label]["n"], check[label]["wins"]) != (entry["n"], entry["wins"]):
                mismatches.append(label)
            paired = entry.get("vs_seen")
            if paired and paired.get("pairs") and abs(paired["drop"] - check[label]["drop"]) > 1e-9:
                mismatches.append(label + " drop")
    listed = jobs(QUEUE_STATUS, args.year)
    record = {"issue": "AFFO-62", "stage": "S4-0", "commit": args.commit, "ckpt": config["ckpt"],
              "base_seed": config["base_seed"], "episodes_per_cell": config["episodes"], "clients": config["clients"],
              "cells": cells, "episodes_recorded": len(rows),
              "episodes_per_cell_recorded": {c: check[c]["n"] for c in cells},
              "jobs": listed, "gpu_hours": round(sum(j["hours"] for j in listed), 3), "gpu_budget_hours": BUDGET_HOURS,
              "summary": summary, "recount_matches_summary": not mismatches, "recount_mismatches": mismatches,
              "note": "the eval job ran from the worktree at its submission; the code was committed afterwards "
                      "unchanged (config.json _source.commit is the branch point)"}
    (args.run / "run_record.json").write_text(json.dumps(record, indent=2))
    print(json.dumps({k: record[k] for k in ("episodes_recorded", "gpu_hours", "recount_matches_summary")}))


if __name__ == "__main__":
    main()
