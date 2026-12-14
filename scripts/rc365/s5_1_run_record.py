"""The S5-1 run record (AFFO-66): `$W/runs/rc365_category/s5_1_v1/run_record.json`.

Commit, seeds, checkpoint paths, data composition, the queue jobs of this issue with their GPU hours (from the queue's
status.tsv, the source of truth), the evaluation episode counts, and the pre-registration commit and its time against the first
evaluation job's start. Standard library only; run after the evaluation:
  python scripts/rc365/s5_1_run_record.py --commit <sha> --prereg-commit <sha>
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
JOB = re.compile(r"s5_1_")
YEAR = 2026


def when(text: str) -> datetime:
    return datetime.strptime(f"{YEAR} {text}", "%Y %m-%d %H:%M")


def queue_jobs(path: Path = STATUS) -> list[dict]:
    """Jobs of S5-1 in status.tsv: name, card count (share column), start, end, exit code, hours (end - start)."""
    jobs = []
    for line in path.read_text().splitlines():
        cols = line.split("\t")
        if len(cols) >= 5 and JOB.search(cols[0]):
            start, end = when(cols[2]), when(cols[3])
            jobs.append({"job": cols[0], "start": cols[2], "end": cols[3], "exit": int(cols[4]),
                         "hours": round((end - start).total_seconds() / 3600, 3)})
    return jobs


def eval_counts(root: Path) -> dict:
    out = {}
    for group in sorted(p.name for p in root.iterdir() if (p / "episodes.jsonl").exists()):
        rows = [json.loads(x) for x in (root / group / "episodes.jsonl").read_text().splitlines() if x.strip()]
        cells: dict[str, list[int]] = {}
        for r in rows:
            wins, n = cells.get(r["condition"], [0, 0])
            cells[r["condition"]] = [wins + int(bool(r["success"])), n + 1]
        out[group] = cells
    return out


def git(*args: str, repo: Path) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True).stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--prereg-commit", required=True)
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--out", type=Path, default=W / "runs/rc365_category/s5_1_v1")
    args = ap.parse_args()
    jobs = queue_jobs()
    evals = [j for j in jobs if "eval" in j["job"] and "trial" not in j["job"]]
    first_eval = min(when(j["start"]) for j in evals) if evals else None  # the trial (a few episodes, to time them) is listed apart
    trial = [j for j in jobs if "eval" in j["job"] and "trial" in j["job"]]
    prereg_time = datetime.fromisoformat(git("show", "-s", "--format=%cI", args.prereg_commit, repo=args.repo)).replace(tzinfo=None)
    record = {
        "commit": args.commit, "prereg_commit": args.prereg_commit, "prereg_commit_time": prereg_time.isoformat(timespec="seconds"),
        "first_trial_eval_job_start (status.tsv has minutes only)": min((j["start"] for j in trial), default=None),
        "first_eval_job_start": None if first_eval is None else first_eval.isoformat(timespec="minutes"),
        "prereg_before_first_eval": None if first_eval is None else bool(prereg_time < first_eval),
        "base_seed": 4000, "clients": 12, "episodes_per_cell": 60,
        "checkpoints": {"C0": "runs/rc365_category/s5_1_v1/merged/affo20_R0_merged_4000",
                        "I-GT": "runs/rc365_category/s5_1_v1/merged/s2_2_F_merged_4000 (S2-2's F, not retrained)",
                        "K-GT": "runs/rc365_category/s5_1_v1/merged/s5_1_K_GT_merged_4000", "K-Pred": "K-GT's, with the head in runs/rc365_category/s5_1_v1/head"},
        "composition": json.loads((args.out / "composition.json").read_text()) if (args.out / "composition.json").exists() else None,
        "queue_jobs": jobs, "gpu_hours_total": round(sum(j["hours"] for j in jobs), 3), "gpu_hours_cap": 10,
        "evaluation": eval_counts(args.out / "eval"),
    }
    (args.out / "run_record.json").write_text(json.dumps(record, indent=2))
    print(json.dumps({k: record[k] for k in ("prereg_before_first_eval", "gpu_hours_total", "evaluation")}, indent=2))


if __name__ == "__main__":
    main()
