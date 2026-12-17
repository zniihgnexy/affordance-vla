"""Run record of S5-2 (AFFO-71): commits, the frame manifest's hash, parameters, CPU / GPU use, output timestamps.

The timestamps show acceptance criterion 3: the registration commit is earlier than the first scoring on M_tall_thin.

  python scripts/affordance/s5_2_run_record.py --run $W/runs/rc365_category/s5_2_reg_v1 \
      --bench $W/runs/rc365_category/s5_bench_v1 --registration-commit 569fe9b
"""

from __future__ import annotations

import argparse
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from affordance_vla.affordance.s5_bench import sha256
from affordance_vla.config import git_commit, load_config

REPO = Path(__file__).resolve().parents[2]
QUEUE_STATUS = Path("/home/xinyizheng/vid_tokenizer/queue/status.tsv")
JOBS = ("164_s5_2_s32_head.sh",)
CONFIGS = ("s5_bench.yaml", "s5_score.yaml", "s5_register.yaml")


def iso(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()


def gpu_jobs() -> list[dict]:
    """Rows of the queue status for this task's jobs: name, card, start, end, exit code and hours (end - start)."""
    out = []
    for line in QUEUE_STATUS.read_text().splitlines():
        f = line.split("\t")
        if f[0] in JOBS:
            year = datetime.now().year
            t0, t1 = (datetime.strptime(f"{year}-{x}", "%Y-%m-%d %H:%M") for x in (f[2], f[3]))
            out.append({"job": f[0], "card": f[1], "start": f[2], "end": f[3], "exit": int(f[4]),
                        "hours": round((t1 - t0).total_seconds() / 3600, 3)})  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--registration-commit", required=True)
    args = ap.parse_args()
    run, bench = Path(args.run), Path(args.bench)
    reg = args.registration_commit
    first_score = min(
        iso(p) for p in (run / "scores" / "scores.json", run / "scores_cpu" / "scores.json") if p.exists()
    )
    jobs = gpu_jobs()
    record = {
        "task": "AFFO-71 (S5-2)",
        "commit": git_commit(REPO),
        "benchmark_commit": git("log", "--format=%h", "-1", "--", "affordance_vla/affordance/s5_bench.py"),
        "registration_commit": reg,
        "registration_commit_time": git("show", "-s", "--format=%cI", reg),
        "first_scoring_file_time_utc": first_score,
        "manifest_sha256": sha256(bench / "manifest.json"),
        "parameters": {name: load_config(REPO / "configs/affordance" / name) for name in CONFIGS},
        "outputs": {
            d: {
                "files": len(list((run / "preds" / d).glob("*.json"))),
                "last_written_utc": iso(run / "preds" / d / "M_seen_000.json"),
            }
            for d in ("b_geo", "b_oracle", "roundtrip", "s32")
        },
        "blind_check": (run / "blind_check.txt").read_text().strip().splitlines()[-1],
        "cpu": "CPU only, no simulator process: single server processes",
        "gpu_jobs": jobs,
        "gpu_hours": round(sum(j["hours"] for j in jobs), 3),
        "gpu_budget_hours": 0.2,
        "b_vlm": "not run",
    }
    (run / "run_record.json").write_text(json.dumps(record, indent=1, default=str))
    print(
        json.dumps(
            {k: record[k] for k in ("commit", "registration_commit_time", "first_scoring_file_time_utc", "gpu_hours")}
        )
    )


if __name__ == "__main__":
    main()
