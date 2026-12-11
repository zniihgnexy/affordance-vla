"""AFFO-59 (S3-1): write `run_record.json` into the output folder.

It holds the commits, configs, seeds and the queue jobs with their GPU hours. Reads the queue's `status.tsv`
(columns: job, card, start, end, exit code; times are `MM-DD HH:MM`, one year, server time).

  python scripts/rc365/s3_1_run_record.py
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
STATUS = Path(os.environ.get("QUEUE", "/home/xinyizheng/vid_tokenizer/queue")) / "status.tsv"
OUT = W / "runs/affordance_module/s3_1_content_v1"
YEAR = 2026
NOTES = {
    "164_s3_1_train_L1.sh": "failed at start: accelerate port 29500 taken by L2 (log s3_1_L1/train.log); "
                            "resubmitted as L1b",
    "164_s3_1_train_L1b.sh": "L1 trained (MAIN_PORT=29511); same run folder, RESUME=1",
    "164_s3_1_train_L2.sh": "L2 trained to 4000 steps; exit code 2 = bash syntax error at the last line of "
                            "run_train_plan_gpu.sh, edited (MAIN_PORT) while the job ran; training ended with exit=0",
}
COMMITS = {"keep mask, L1/L2 configs, launcher": "d54c268", "edits, pose, scripts": "1d67368", "all": "see git log"}
SEEDS = {
    "counterfactual plans": "p_moved 0.5, p_other 0.15, seed 42",
    "episodes": "crc32(1234/task/index) as AFFO-16/19",
    "closed loop": "episodes=10: the first 10 seeds of the 20 of plan_eval_A",
    "edits": "configs/rc365/s3_1/edits.yaml seed 0",
    "bootstrap": "seed 0, 4000 resamples",
}
CONFIGS = [
    "configs/rc365/s3_1/L1.yaml", "configs/rc365/s3_1/L2.yaml", "configs/rc365/s3_1/edits.yaml",
    "configs/rc365/s3_1/openloop.yaml", "configs/rc365/s3_1/eval.yaml", "configs/rc365/s3_1/closed_loop.yaml",
]


def hours(start: str, end: str) -> float:
    def parse(text: str) -> datetime:
        return datetime.strptime(f"{YEAR}-{text}", "%Y-%m-%d %H:%M")
    return round((parse(end) - parse(start)).total_seconds() / 3600, 2)


def main() -> None:
    jobs = []
    for line in STATUS.read_text().splitlines():
        cells = line.split("\t")
        if len(cells) >= 5 and cells[0].startswith("164_s3_1_"):
            name, card, start, end, code = cells[:5]
            jobs.append({"job": name, "card": int(card), "start": start, "end": end, "exit": int(code),
                         "gpu_hours": hours(start, end), "note": NOTES.get(name, "")})
    record = {
        "issue": "AFFO-59 (S3-1)", "branch": "agent/vla-engineer/affo-59", "commits": COMMITS, "seeds": SEEDS,
        "configs": CONFIGS, "queue_jobs": jobs, "gpu_hours_total": round(sum(j["gpu_hours"] for j in jobs), 2),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run_record.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(jobs)} jobs, {record['gpu_hours_total']} GPU hours -> {OUT / 'run_record.json'}")


if __name__ == "__main__":
    main()
