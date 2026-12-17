"""The S6-2 run record (AFFO-83): `$W/runs/rc365_category/s6_2_v1/run_record.json`.

Commits, the pre-registration commit and its time against the first evaluation job's start (queue status.tsv, server local time), the
plan files' record source, the queue jobs of this issue with their GPU hours (status.tsv is the source of truth), the evaluation episode
counts and the wiring check. Standard library only; run after the evaluation:
  python scripts/rc365/s6_2_run_record.py --commit <sha> --prereg-commit <sha>
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from datetime import datetime
from pathlib import Path

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
STATUS = Path("/home/xinyizheng/vid_tokenizer/queue/status.tsv")
JOB = re.compile(r"s6_2_")
YEAR = 2026
GPU_CAP_H = 2.0


def when(text: str) -> datetime:
    return datetime.strptime(f"{YEAR} {text}", "%Y %m-%d %H:%M")


def queue_jobs(path: Path = STATUS) -> list[dict]:
    jobs = []
    for line in path.read_text().splitlines():
        cols = line.split("\t")
        if len(cols) >= 5 and JOB.search(cols[0]):
            start, end = when(cols[2]), when(cols[3])
            jobs.append({"job": cols[0], "card": cols[1], "start": cols[2], "end": cols[3], "exit": int(cols[4]),
                         "hours": round((end - start).total_seconds() / 3600, 3)})
    return jobs


def eval_counts(root: Path) -> dict:
    out = {}
    for group in sorted(p.name for p in root.iterdir() if (p / "episodes.jsonl").exists()):
        rows = [json.loads(x) for x in (root / group / "episodes.jsonl").read_text().splitlines() if x.strip()]
        cells: dict[str, list] = {}
        for r in rows:
            wins, n, clients = cells.get(r["condition"], [0, 0, 0])
            cells[r["condition"]] = [wins + int(bool(r["success"])), n + 1, clients]
        out[group] = {c: {"wins": v[0], "n": v[1]} for c, v in cells.items()}
        cfg = json.loads((root / group / "config.json").read_text())
        out[group]["clients"] = cfg.get("clients")
    return out


def git(*args: str, repo: Path) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--prereg-commit", required=True)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--out", type=Path, default=W / "runs/rc365_category/s6_2_v1")
    args = ap.parse_args()
    jobs = queue_jobs()
    jobs_t = [{"start": when(j["start"]), "end": when(j["end"])} for j in jobs]
    trial = [j for j in jobs if "trial" in j["job"]]
    evals = [j for j in jobs if "eval" in j["job"] and "trial" not in j["job"]]
    first_eval = min((when(j["start"]) for j in evals), default=None)
    first_any = min((when(j["start"]) for j in jobs), default=None)
    prereg = datetime.fromisoformat(git("show", "-s", "--format=%cI", args.prereg_commit, repo=args.repo)).replace(tzinfo=None)
    total = round(sum(j["hours"] for j in jobs), 3)
    record = {
        "commit": args.commit, "prereg_commit": args.prereg_commit, "prereg_commit_time (server local)": prereg.isoformat(timespec="seconds"),
        "first_job_start (trial included)": None if first_any is None else first_any.isoformat(timespec="minutes"),
        "first_formal_eval_job_start": None if first_eval is None else first_eval.isoformat(timespec="minutes"),
        "prereg_before_first_job": None if first_any is None else bool(prereg < first_any),
        "base_seed": 4000, "clients": 12, "episodes_per_cell": 60,
        "checkpoint": "runs/rc365_category/s5_1_v1/merged/s5_1_K_GT_merged_4000 (K-GT's, as AFFO-66)",
        "groups_not_rerun": "K-GT: episodes.jsonl of runs/rc365_category/s5_1_v1/eval",
        "one_closed_loop_job_at_a_time": not any(a["start"] < b["end"] and b["start"] < a["end"]
                                                 for i, a in enumerate(jobs_t) for b in jobs_t[i + 1:]),
        "queue_jobs": jobs, "trial_jobs": [j["job"] for j in trial], "gpu_hours_total": total, "gpu_hours_cap": GPU_CAP_H,
        "within_cap": total <= GPU_CAP_H, "evaluation": eval_counts(args.out / "eval"),
    }
    (args.out / "run_record.json").write_text(json.dumps(record, indent=2))
    print(json.dumps({k: record[k] for k in ("prereg_before_first_job", "gpu_hours_total", "within_cap", "evaluation")}, indent=2))


if __name__ == "__main__":
    main()
