"""AFFO-59 S3-1 open loop (CPU, numpy): the gain of each plan-content level on S2-2's held-out snapshots.

Reads the snapshots of S2-2 (read only) and `pred_<run>_<step>.npz` of L1, L2 (this issue) and L3 (= S2-2's `s2_2_F`,
linked into the predictions folder) and reports, per level and step, with 95 % intervals (episodes resampled whole): the
real edit's gain gamma and cosine along its own direction, the same for the random-direction edit of the same size, and
their difference ("preference for the object": reported, not a pass criterion, AFFO-56 group 6). Writes
`<report.out>/openloop_summary.json` and `openloop_tables.md`.

  /data/xinyizheng/envs/starvla/bin/python scripts/rc365/s3_1_openloop_report.py \
      --config configs/rc365/s3_1/openloop.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from affordance_vla.analysis.q7_gain import gain_summary  # noqa: E402
from affordance_vla.config import load_config, resolved  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
LEVELS = {"s3_1_L1": "L1", "s3_1_L2": "L2", "s2_2_F": "L3"}


def interval(block: dict, digits: int = 2) -> str:
    return f"{block['value']:.{digits}f} [{block['low']:.{digits}f}, {block['high']:.{digits}f}]"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    snapdir, r = W / cfg["snapshots"]["out"], cfg["report"]
    snap = dict(np.load(snapdir / "snapshots.npz"))
    meta = json.loads((snapdir / "snapshots_meta.json").read_text())["snapshots"]
    episodes = [f"{m['task']}/{m['episode']}" for m in meta]
    summary: dict = {"n_snapshots": len(meta), "n_episodes": len(set(episodes)), "levels": {}}
    rows = []
    for path in sorted((W / cfg["infer"]["out"]).glob("pred_*.npz")):
        run, step = path.stem[len("pred_"):].rsplit("_", 1)
        if run not in LEVELS:
            continue
        pred = np.load(path)["pred"]
        gain = gain_summary(pred, snap["label_change"], snap["mask"], episodes, r["n_boot"], r["seed"])
        summary["levels"][f"{LEVELS[run]}_{step}"] = {"run": run, "step": int(step), "gain": gain}
        rows.append((LEVELS[run], int(step), gain))
    head = f"# Open-loop gain by plan-content level: {len(meta)} snapshots, {len(set(episodes))} episodes\n\n"
    text = [head,
            "gamma: share of the intended change realised, cosine: its direction, both along the edit's own direction. "
            "Real = the plan moved to another real target; control = moved by the same distance in a random direction. "
            "Real - control (\"preference for the object\") is reported only. 95 % intervals, episodes resampled.\n\n",
            "| level | step | gamma real | cosine real | gamma control | cosine control | gamma real - control |\n"
            "| --- | --- | --- | --- | --- | --- | --- |\n"]
    for level, step, g in sorted(rows):
        text.append(f"| {level} | {step} | {interval(g['real']['gamma'])} | {interval(g['real']['cosine'])} "
                    f"| {interval(g['control']['gamma'])} | {interval(g['control']['cosine'])} "
                    f"| {interval(g['real_vs_control']['gamma_minus_control'])} |\n")
    summary["config"] = resolved(cfg, args.config, args.set, REPO)["_source"]
    out = W / r["out"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "openloop_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    (out / "openloop_tables.md").write_text("".join(text))
    print("".join(text))


if __name__ == "__main__":
    main()
