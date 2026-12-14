"""AFFO-53 figures of the interface diagnostics: Q1 (where the first event went, paired displacement f) and Q7 (gain).

Reads `q1_summary.json`, `q1_pairs.csv` and, if present, `q7_summary.json` from `$W/runs/affordance_module/s1_2_diag_v1`
and writes `q1_follow.png`, `q7_gain.png` and copies of the two summaries to `--out`
(default `report/media/weekly_2026_12_07/interface_diagnostics`, tracked).

  /data/xinyizheng/envs/starvla/bin/python scripts/rc365/s1_2_plot_diagnostics.py
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
REPO = Path(__file__).resolve().parents[2]
COLOURS = {"followed": "#c0392b", "original": "#2e86c1", "elsewhere": "#7f8c8d", "none": "#d5d8dc"}


def plot_q1(root: Path, out: Path) -> None:
    summary = json.loads((root / "q1/q1_summary.json").read_text())["A"]
    with (root / "q1/q1_pairs.csv").open() as handle:
        pairs = list(csv.DictReader(handle))
    models = [m for m in ("R1", "R2", "R3") if m in summary]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1, 1.2]})
    bottom = np.zeros(len(models))
    for kind in ("followed", "original", "elsewhere", "none"):
        share = np.array([summary[m]["given"]["moved"]["all"]["outcome_5"]["counts"][kind] /
                          summary[m]["given"]["moved"]["all"]["n"] for m in models]) * 100
        left.bar(models, share, bottom=bottom, color=COLOURS[kind], label=kind)
        bottom += share
    left.set(ylabel="% of all 160 episodes", title="First event, moved plan (5 cm)")
    left.legend(frameon=False, fontsize=8, loc="upper right")
    data = [[float(p["f"]) for p in pairs if p["model"] == m] for m in models]
    right.boxplot(data, tick_labels=models, showfliers=False)
    for k, values in enumerate(data, start=1):
        jitter = np.random.default_rng(k).uniform(-0.18, 0.18, len(values))
        right.scatter(k + jitter, values, s=6, color="#34495e", alpha=0.35)
    right.axhline(0.5, color="#c0392b", lw=1, ls="--")
    right.axhline(0.0, color="#7f8c8d", lw=0.8)
    outside = [sum(not -1.5 <= v <= 2.5 for v in values) for values in data]
    right.set(ylabel="f = displacement towards the moved contact / 10 cm", ylim=(-1.5, 2.5),
              title="Paired displacement f (160 pairs per model)")
    for k, n in enumerate(outside, start=1):
        if n:
            right.annotate(f"{n} outside", (k, 2.4), ha="center", fontsize=8, color="#7f8c8d")
    fig.tight_layout()
    fig.savefig(out / "q1_follow.png", dpi=150)
    plt.close(fig)


def plot_q7(root: Path, out: Path) -> None:
    path = root / "q7/q7_summary.json"
    if not path.exists():
        return
    summary = json.loads(path.read_text())["checkpoints"]
    runs = sorted({k.rsplit("_", 1)[0] for k in summary})
    fig, axes = plt.subplots(1, len(runs), figsize=(4.2 * len(runs), 3.8), sharey=True, squeeze=False)
    for ax, run in zip(axes[0], runs):
        steps = sorted(int(k.rsplit("_", 1)[1]) for k in summary if k.rsplit("_", 1)[0] == run)
        for key, label, colour in (("real", "real other target", "#c0392b"),
                                   ("control", "random direction, same size", "#7f8c8d")):
            g = [summary[f"{run}_{s}"]["gain"][key]["gamma"] for s in steps]
            error = [[x["value"] - x["low"] for x in g], [x["high"] - x["value"] for x in g]]
            ax.errorbar(np.array(steps) / 1000, [x["value"] for x in g], yerr=error, marker="o", capsize=3,
                        color=colour, label=label)
        ax.axhspan(0.7, 1.0, color="#27ae60", alpha=0.08)
        ax.axhspan(-0.1, 0.3, color="#c0392b", alpha=0.06)
        ax.set(title=run, xlabel="training steps (k)")
    axes[0][0].set_ylabel("gain gamma (share of the label change realised)")
    axes[0][0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "q7_gain.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="runs/affordance_module/s1_2_diag_v1")
    parser.add_argument("--out", default="report/media/weekly_2026_12_07/interface_diagnostics")
    args = parser.parse_args()
    root, out = W / args.root, REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    plot_q1(root, out)
    plot_q7(root, out)
    for name in ("q1/q1_summary.json", "q7/q7_summary.json"):
        if (root / name).exists():
            shutil.copy(root / name, out / Path(name).name)
    print("figures in", out)


if __name__ == "__main__":
    main()
