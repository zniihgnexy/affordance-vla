"""AFFO-55 (S2-2): write `run_record.json` into the output folder.

It holds the commits, configs, seeds and the queue jobs with their GPU hours. Reads the queue's `status.tsv`
(columns: job, card, start, end, exit code; times are `MM-DD HH:MM`, one year, server time).

  python scripts/rc365/s2_2_run_record.py
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
STATUS = Path(os.environ.get("QUEUE", "/home/xinyizheng/vid_tokenizer/queue")) / "status.tsv"
OUT = W / "runs/affordance_module/s2_2_injection_v1"
YEAR = 2026
NOTES = {
    "164_s2_2_train_FM.sh": "F trained; the M half failed at step 0 (out of memory, another process on the card); "
                            "exit code 0 hides it",
    "164_s2_2_train_M.sh": "M trained again alone (first log: s2_2_M/train_failed_oom_first_try.log)",
    "164_s2_2_openloop.sh": "crashed at route F: hooks of several routes on one class (fixed in e186586)",
}
COMMITS = {"train F, M and check": "603b8d7", "open loop (second run), closed loop, reports": "e186586"}
SEEDS = {
    "counterfactual plans": "p_moved 0.5, p_other 0.15, seed 42",
    "episodes": "crc32(1234/task/index) as AFFO-16/19",
    "closed loop": "episodes=10: the first 10 seeds of the 20 of plan_eval_A",
    "bootstrap": "seed 0, 4000 resamples",
}
CONFIGS = [
    "configs/rc365/s2_2/F.yaml", "configs/rc365/s2_2/M.yaml", "configs/rc365/s2_2/openloop.yaml",
    "configs/rc365/s2_2/closed_loop.yaml", "configs/rc365/plan_eval_A.yaml",
]


def hours(start: str, end: str) -> float:
    def parse(text: str) -> datetime:
        return datetime.strptime(f"{YEAR}-{text}", "%Y-%m-%d %H:%M")
    return round((parse(end) - parse(start)).total_seconds() / 3600, 2)


def main() -> None:
    jobs = []
    for line in STATUS.read_text().splitlines():
        cells = line.split("\t")
        if len(cells) >= 5 and cells[0].startswith("164_s2_2_"):
            name, card, start, end, code = cells[:5]
            jobs.append({"job": name, "card": int(card), "start": start, "end": end, "exit": int(code),
                         "gpu_hours": hours(start, end), "note": NOTES.get(name, "")})
    record = {
        "issue": "AFFO-55 (S2-2)", "branch": "agent/vla-engineer/affo-55", "commits": COMMITS, "seeds": SEEDS,
        "configs": CONFIGS, "queue_jobs": jobs, "gpu_hours_total": round(sum(j["gpu_hours"] for j in jobs), 2),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run_record.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(jobs)} jobs, {record['gpu_hours_total']} GPU hours -> {OUT / 'run_record.json'}")


if __name__ == "__main__":
    main()
