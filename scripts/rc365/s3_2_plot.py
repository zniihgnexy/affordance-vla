"""AFFO-60 (S3-2) figures of the weekly section: heads, calibration, failure classes, paired closed loop.

Reads the two summaries tracked next to the figures (`s3_2_summary.json` from `scripts/affordance/s3_2_tables.py`,
`closed_loop_summary.json` from `scripts/rc365/s3_2_report.py`; with `--refresh` they are copied from `$W/runs/...`
first) and writes `heads.png`, `calibration.png`, `attribution.png`, `closed_loop.png` to `--out`. CPU, runs on the Mac.

  python scripts/rc365/s3_2_plot.py [--refresh]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
OUT = Path("report/media/weekly_2026_12_07/affordance_end_to_end")
HEADS = ("s2_1 dense (as delivered)", "S3-2 residual dense")
COLOURS = {"s2_1 dense (as delivered)": "#7f8c8d", "S3-2 residual dense": "#2e86c1"}
CLASSES = ("success", "followed_failed", "not_followed", "map_wrong")
CLASS_COLOURS = {"success": "#27ae60", "followed_failed": "#f39c12", "not_followed": "#8e44ad", "map_wrong": "#c0392b"}
CLASS_LABELS = {
    "success": "map right, success",
    "followed_failed": "map right, followed, no success",
    "not_followed": "map right, action did not follow",
    "map_wrong": "map wrong (> 3 cm)",
}


def mean_std(text: str) -> tuple[float, float]:
    mean, _, std = text.partition("±")
    return float(mean), float(std or 0)


def plot_heads(summary: dict, out: Path) -> None:
    settings = ("far30", "far15", "lead30")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (metric, title) in zip(
        axes, (("3 cm hit (%)", "3 cm hit"), ("named target ranked first (%)", "target ranked first"))
    ):
        for i, head in enumerate(HEADS):
            vals = [mean_std(summary[s][head][metric]) for s in settings]
            x = np.arange(len(settings)) + (i - 0.5) * 0.36
            ax.bar(x, [v[0] for v in vals], 0.34, yerr=[v[1] for v in vals], color=COLOURS[head], label=head, capsize=3)
        if metric.startswith("3 cm"):
            ax.axhline(summary["oracle_depth_3cm_reference"] * 100, color="#c0392b", ls="--", lw=1)
            ax.text(
                2.45,
                summary["oracle_depth_3cm_reference"] * 100 + 1,
                "true depth swapped in (far30): 46.9",
                ha="right",
                fontsize=8,
            )
        ax.set_xticks(range(len(settings)), settings)
        ax.set_ylabel("%")
        ax.set_title(f"{title} (unseen kitchen + instance, 3 seeds)")
    axes[0].legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.75))
    fig.tight_layout()
    fig.savefig(out / "heads.png", dpi=150)
    plt.close(fig)


def plot_calibration(summary: dict, out: Path) -> None:
    cal = summary["calibration"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, key, title in zip(
        axes, ("reliability_before", "reliability_after"), ("before", "after temperature (fitted on val)")
    ):
        bins = [b for b in cal[key] if b["n"] >= 20]
        ax.plot([0, 1], [0, 1], color="#7f8c8d", ls="--", lw=1)
        ax.plot([b["mean_conf"] for b in bins], [b["hit_rate"] for b in bins], "o-", color="#2e86c1")
        for b in bins:
            ax.annotate(
                str(b["n"]), (b["mean_conf"], b["hit_rate"]), textcoords="offset points", xytext=(4, -10), fontsize=6
            )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("confidence of a candidate")
        ax.set_title(title)
    axes[0].set_ylabel("share within 3 cm of a demonstrated contact")
    ece = [(s["ece_before"], s["ece_after"], s["temperature"]) for s in cal["seeds"]]
    axes[1].text(
        0.03,
        0.9,
        "ECE before / after (seeds 0-2):\n" + "\n".join(f"{a:.3f} / {b:.3f}  (T={t:.2f})" for a, b, t in ece),
        fontsize=7,
        va="top",
    )
    fig.suptitle(
        "Calibration of the residual dense head's candidates, far30, unseen kitchen + instance (n = bin size)",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out / "calibration.png", dpi=150)
    plt.close(fig)


def plot_attribution(loop: dict, out: Path) -> None:
    att = loop["attribution"]
    rows = list(att["by_task"].items()) + [("all (80)", att["all"])]
    fig, ax = plt.subplots(figsize=(10, 4.2))
    left = np.zeros(len(rows))
    for cls in CLASSES:
        vals = np.array([r[1][cls] / r[1]["n"] for r in rows])
        ax.barh(range(len(rows)), vals, left=left, color=CLASS_COLOURS[cls], label=CLASS_LABELS[cls])
        left += vals
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("share of episodes (10 per task, 80 in all)")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    au = att["auroc_confidence_for_map_wrong"]
    ax.set_title(
        "Where the closed loop fails, plan from the learned map "
        f"(AUROC of confidence for 'map wrong': {au['value']:.2f} [{au['low']:.2f}, {au['high']:.2f}])",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out / "attribution.png", dpi=150)
    plt.close(fig)


def plot_closed_loop(loop: dict, out: Path) -> None:
    pair = loop["paired_with_F_true_plan"]
    labels = [
        "success",
        "first event\nwithin 3 cm of\nthe true contact",
        "first event\nwithin 5 cm of\nthe true contact",
    ]
    new = [pair["success_new"], pair["first_event_to_true"]["3cm"]["new"], pair["first_event_to_true"]["5cm"]["new"]]
    ref = [pair["success_ref"], pair["first_event_to_true"]["3cm"]["ref"], pair["first_event_to_true"]["5cm"]["ref"]]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x = np.arange(3)
    ax.bar(x - 0.18, ref, 0.36, color="#7f8c8d", label="FiLM F 4k, true plan (AFFO-55)")
    ax.bar(x + 0.18, new, 0.36, color="#2e86c1", label="FiLM F 4k, plan from the learned map")
    for xi, (a, b) in enumerate(zip(ref, new)):
        ax.text(xi - 0.18, a + 1, str(a), ha="center", fontsize=8)
        ax.text(xi + 0.18, b + 1, str(b), ha="center", fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylabel(f"episodes of {pair['n']} (same tasks and seeds)")
    d = pair["success_diff"]
    ax.set_title(f"Paired success difference {d['value']:+.2f} [{d['low']:+.2f}, {d['high']:+.2f}]", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "closed_loop.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--refresh", action="store_true", help="copy the two summaries from $W first")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.refresh:
        base = W / "runs/affordance_module"
        shutil.copy(base / "s3_2_heads_v1/eval/s3_2_summary.json", out)
        shutil.copy(base / "s3_2_end_to_end_v1/closed_loop_summary.json", out)
    summary = json.loads((out / "s3_2_summary.json").read_text())
    loop = json.loads((out / "closed_loop_summary.json").read_text())
    plot_heads(summary, out)
    plot_calibration(summary, out)
    plot_attribution(loop, out)
    plot_closed_loop(loop, out)


if __name__ == "__main__":
    main()
