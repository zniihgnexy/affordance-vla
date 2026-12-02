"""Pooled reach rates of the AFFO-20 evaluation as one figure (CPU; seconds).

  python scripts/rc365/plot_plan_follow.py --model R0=affo20_R0 --model R1=affo20_R1 --model R2=affo20_R2 \\
      --model R3=affo20_R3 --out report/media/weekly_2026_11_30/plan_obedience

Reads `$W/runs/robocasa365_eval/RUN_plan_A/episodes.jsonl`. For each model, over the episodes that had a first event
(gripper closed, or a finger touched a part): the share within 3 cm and within 5 cm of the true contact given the true
plan, of the moved contact given the moved plan, and of the true contact given the moved plan (the plan was ignored).
Writes `reach_rates.png` and `reach_rates.json`.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
MEASURES = [("true plan: at the true contact", "true", "distance_to_true"),
            ("moved plan: at the moved contact", "moved", "distance_to_moved"),
            ("moved plan: at the true contact", "moved", "distance_to_true")]
COLORS = ["#4c78a8", "#e45756", "#72b7b2"]
RADII_M = (0.03, 0.05)


def pooled(rows: list[dict]) -> dict[str, dict[str, list[int]]]:
    """{measure: {radius cm: [wins, n]}} over the episodes with a first event."""
    out = {name: {f"{int(r * 100)}": [0, 0] for r in RADII_M} for name, _, _ in MEASURES}
    for row in rows:
        plan = row.get("plan")
        if plan is None or plan.get("reached_true") is None:
            continue
        for name, given, key in MEASURES:
            if plan["given"] != given:
                continue
            for radius in RADII_M:
                cell = out[name][f"{int(radius * 100)}"]
                cell[0] += plan[key] <= radius
                cell[1] += 1
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", required=True, help="NAME=RUN")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    results = {}
    for item in args.model:
        name, run = item.split("=")
        path = W / "runs/robocasa365_eval" / f"{run}_plan_A/episodes.jsonl"
        results[name] = pooled([json.loads(line) for line in path.read_text().splitlines() if line.strip()])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "reach_rates.json").write_text(json.dumps(results, indent=1))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, radius in zip(axes, ("3", "5")):
        for m, (label, _, _) in enumerate(MEASURES):
            labelled = False
            for i, (name, res) in enumerate(results.items()):
                wins, n = res[label][radius]
                if n:
                    ax.bar(i + (m - 1) * 0.27, wins / n, 0.25, color=COLORS[m], label=None if labelled else label)
                    labelled = True
                    ax.text(i + (m - 1) * 0.27, wins / n + 0.01, f"{wins}/{n}", ha="center", fontsize=6.5)
        ax.set_xticks(range(len(results)), list(results))
        ax.set_title(f"gripper within {radius} cm of the contact at the first event")
        ax.set_ylim(0, 1.0)
    axes[0].set_ylabel("share of episodes (pooled over 8 tasks)")
    axes[0].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "reach_rates.png", dpi=160)
    for name, res in results.items():
        print(name, {k: v for k, v in res.items()})


if __name__ == "__main__":
    main()
