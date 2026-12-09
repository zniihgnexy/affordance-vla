"""AFFO-60 (S3-2): `run_record.json` of the two output folders (commit, seeds, queue jobs, GPU hours; CPU).

Reads the queue status.tsv for the jobs 164_s3_2_* (name, card, start, end, exit code), the heads train_record.json
and the end-to-end run's `config.json`, and writes `run_record.json` into `s3_2_heads_v1/` and `s3_2_end_to_end_v1/`.

  python scripts/affordance/s3_2_run_record.py --commit <sha of the code that made the runs>
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
STATUS = Path("/home/xinyizheng/vid_tokenizer/queue/status.tsv")
HEADS_JOBS = ("164_s3_2_train_heads.sh",)
END_TO_END_JOBS = ("164_s3_2_predict.sh", "164_s3_2_smoke.sh", "164_s3_2_eval.sh")


def queue_jobs(names: tuple[str, ...]) -> list[dict]:
    jobs = []
    for line in STATUS.read_text().splitlines():
        name, card, start, end, code = (line.split("\t") + [""] * 5)[:5]
        if name in names:
            fmt = "%m-%d %H:%M"
            hours = (datetime.strptime(end, fmt) - datetime.strptime(start, fmt)).total_seconds() / 3600
            jobs.append(
                {
                    "job": name,
                    "card": int(card),
                    "start": start,
                    "end": end,
                    "exit": int(code),
                    "wall_hours": round(hours, 2),
                }
            )
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--commit", required=True, help="commit holding the code of these runs")
    args = ap.parse_args()
    root = W / "runs/affordance_module"
    heads, end = root / "s3_2_heads_v1", root / "s3_2_end_to_end_v1"
    train = json.loads((heads / "train_record.json").read_text())
    loop = json.loads((end / "closed_loop/s3_2_F_4000_pred_plan/config.json").read_text())
    note = "the runs were made from the uncommitted working tree that became this commit"
    records = {
        heads: {
            "stage": "S3-2 heads (residual-depth dense head, 3 seeds)",
            "commit": args.commit,
            "commit_note": note,
            "seeds": [0, 1, 2],
            "queue_jobs": queue_jobs(HEADS_JOBS),
            "train_record": train,
        },
        end: {
            "stage": "S3-2 end to end (map -> record -> plan -> FiLM F 4k)",
            "commit": args.commit,
            "commit_note": note,
            "head_seed_used": 2,
            "episodes": "8 tasks x first 10 seeds of plan_eval_A, true-plan condition",
            "queue_jobs": queue_jobs(END_TO_END_JOBS),
            "closed_loop_config": loop,
        },
    }
    for folder, record in records.items():
        record["gpu_wall_hours"] = round(sum(j["wall_hours"] for j in record["queue_jobs"]), 2)
        (folder / "run_record.json").write_text(json.dumps(record, indent=1))
        print(folder.name, record["gpu_wall_hours"], "h")


if __name__ == "__main__":
    main()
