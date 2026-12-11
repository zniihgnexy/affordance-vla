"""S5-3: write `<run>/run_record.json` from what the run left behind (commit, seeds, checkpoints, data, GPU hours).

GPU hours are the wall-clock of the queue jobs of this issue (`status.tsv` of the shared queue: start and end of every
`s5_3_*` job), killed jobs included; the per-variant training record is rebuilt from the history files because three
jobs wrote `train_record.json` at the same time. CPU only.

  python scripts/affordance/s5_3_run_record.py --config configs/affordance/s5_3_point.yaml \
      --scores $W/runs/rc365_category/s5_3_point_v1/scores
"""

from __future__ import annotations

import argparse
import collections
import json
import os
from datetime import datetime
from pathlib import Path

from affordance_vla.config import git_commit, load_config

REPO = Path(__file__).resolve().parents[2]
STATUS = Path("/home/xinyizheng/vid_tokenizer/queue/status.tsv")


def queue_jobs(prefix: str = "164_s5_3_") -> list[dict]:
    jobs = []
    for line in STATUS.read_text().splitlines():
        name, card, start, end, code = line.split("\t")[:5]
        if not name.startswith(prefix):
            continue
        fmt = "%m-%d %H:%M"
        minutes = (datetime.strptime(end, fmt) - datetime.strptime(start, fmt)).total_seconds() / 60
        jobs.append({"job": name, "card": card, "start": start, "end": end, "exit": int(code), "minutes": minutes})
    return jobs


def composition(cache: Path) -> dict:
    frames = json.loads((cache / "frames.json").read_text())
    table: dict = collections.defaultdict(
        lambda: {"train_frames": 0, "val_frames": 0, "train_demos": set(), "val_demos": set()}
    )
    for f in frames:
        row = table[f["task"]]
        row[f"{f['part']}_frames"] += 1
        row[f"{f['part']}_demos"].add(f["sample"])
    return {
        "frames": len(frames),
        "main_frames": sum(1 for f in frames if f.get("is_main")),
        "tasks": {
            t: {k: (len(v) if isinstance(v, set) else v) for k, v in r.items()} for t, r in sorted(table.items())
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/affordance/s5_3_point.yaml")
    ap.add_argument("--scores", required=True)
    args = ap.parse_args()
    cfg = load_config(REPO / args.config)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    out = work / cfg["out"]
    jobs = queue_jobs()
    runs = {}
    for v in cfg["variants"]:
        hist = out / "heads" / f"{v}_s0_history.json"
        if hist.exists():
            h = json.loads(hist.read_text())
            runs[v] = {
                "checkpoint": f"{cfg['out']}/heads/{v}_s0.pt",
                "seed": 0,
                "epochs_run": len(h),
                "best_val": min(x["val"] for x in h),
                "best_epoch": min(h, key=lambda x: x["val"])["epoch"],
            }
    record = {
        "issue": "AFFO-72",
        "commit": git_commit(REPO),
        "config": args.config,
        "registered": "configs/affordance/s5_3_register.yaml (commit 39f5b70, before the first scoring)",
        "benchmark": {
            "root": cfg["bench"],
            "commit": json.loads((work / cfg["bench"] / "manifest.json").read_text())["commit"],
        },
        "bench_root": str(work / cfg["bench"]),
        "seeds": cfg["train"]["seeds"],
        "variants": runs,
        "data": composition(out / "cache"),
        "split_check": json.loads((out / "check/split_check.json").read_text()),
        "scores": str(Path(args.scores) / "scores.json"),
        "gpu": {
            "jobs": jobs,
            "total_minutes": sum(j["minutes"] for j in jobs),
            "total_hours": sum(j["minutes"] for j in jobs) / 60,
            "limit_hours": 1.5,
            "approved_limit_hours": 2.1,
            "note": "wall-clock of the queue jobs, killed ones included (two training jobs stopped after 23 min by a "
            "batch-assembly bug, fixed in db60269); the smoke job ran under a minute",
        },
    }
    (out / "run_record.json").write_text(json.dumps(record, indent=1))
    print(f"{out / 'run_record.json'}: {record['gpu']['total_hours']:.2f} GPU h in {len(jobs)} jobs")


if __name__ == "__main__":
    main()
