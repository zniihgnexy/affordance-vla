"""AFFO-59 (S3-1) figures: open-loop gain by level, single-field edit fidelity, closed-loop follow and angle errors.

Reads `openloop/openloop_summary.json`, `edits/edit_summary.json` and `closed_loop/closed_loop_summary.json` from
`$W/runs/affordance_module/s3_1_content_v1` and writes `openloop_gain.png`, `edit_fidelity.png`, `closed_loop.png` and
copies of the three summaries to `--out` (default `report/media/weekly_2026_12_07/affordance_content`, tracked).

  /data/xinyizheng/envs/starvla/bin/python scripts/rc365/s3_1_plot_content.py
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
REPO = Path(__file__).resolve().parents[2]
LEVELS = ("L1", "L2", "L3")
LEVEL_NAMES = {"L1": "L1: contact + kind", "L2": "L2: + approach, closing", "L3": "L3: all 21 numbers"}
FIELDS = ("approach", "closing", "motion")
GREY, RED, BLUE = "#7f8c8d", "#c0392b", "#2e86c1"


def interval(entry: dict) -> tuple[float, float, float]:
    value = entry["value"] if "value" in entry else entry["mean"]
    return value, value - entry["low"], entry["high"] - value


def plot_openloop(root: Path, out: Path) -> None:
    summary = json.loads((root / "openloop/openloop_summary.json").read_text())["levels"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, (metric, title) in zip(axes, (("gamma", "gain gamma"), ("cosine", "cosine"))):
        for k, (key, label, colour, shift) in enumerate((("real", "real other target", RED, -0.06),
                                                          ("control", "random direction, same size", GREY, 0.06))):
            for step, marker in ((2000, "o"), (4000, "s")):
                have = [lv for lv in LEVELS if f"{lv}_{step}" in summary]
                v = [interval(summary[f"{lv}_{step}"]["gain"][key][metric]) for lv in have]
                x = np.arange(len(v)) + shift
                ax.errorbar(x, [a[0] for a in v], yerr=[[a[1] for a in v], [a[2] for a in v]], marker=marker, capsize=3,
                            color=colour, ls="none", mfc=colour if step == 4000 else "white",
                            label=f"{label}, {step // 1000}k")
        ax.set(title=f"open loop, {title}", xticks=range(len(LEVELS)), xticklabels=LEVELS, ylim=(-0.1, 1.0))
        ax.axhline(0, color=GREY, lw=0.6)
    axes[0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "openloop_gain.png", dpi=150)
    plt.close(fig)


def plot_edits(root: Path, out: Path) -> None:
    summary = json.loads((root / "edits/edit_summary.json").read_text())["checkpoints"]["s2_2_F_4000"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    x = np.arange(len(FIELDS))
    for ax, metric, title in ((axes[0], "gamma", "gain gamma (share of the expected change)"),
                              (axes[1], "cosine", "cosine with the expected change")):
        for key, label, colour, dx in (("real", "real edit", RED, -0.15),
                                       ("control", "random axis, same angle", GREY, 0.15)):
            v = [interval(summary[f][key][metric]) for f in FIELDS]
            ax.errorbar(x + dx, [a[0] for a in v], yerr=[[a[1] for a in v], [a[2] for a in v]], fmt="o", capsize=4,
                        color=colour, label=label)
        ax.axhline(0, color=GREY, lw=0.6)
        ticks = [f"{f}\n{summary[f]['n_snapshots']} snap. / {summary[f]['n_episodes']} ep." for f in FIELDS]
        ax.set(xticks=x, xticklabels=ticks, title=f"L3 4k: {title}")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "edit_fidelity.png", dpi=150)
    plt.close(fig)


def share(entry: dict) -> tuple[float, float, float]:
    return interval({"value": entry["share"], "low": entry["low"], "high": entry["high"]})


def plot_closed_loop(root: Path, out: Path) -> None:
    summary = json.loads((root / "closed_loop/closed_loop_summary.json").read_text())
    models = {lv: summary["models"][lv] for lv in LEVELS if lv in summary["models"]}
    names, x = list(models), np.arange(len(models))
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    a, b, c, d = axes

    def bars(ax, getter, shift, colour, label):
        v = [getter(m) for m in models.values()]
        ax.bar(x + shift, [t[0] * 100 for t in v], 0.4, color=colour, label=label,
               yerr=[[t[1] * 100 for t in v], [t[2] * 100 for t in v]], capsize=2)

    bars(a, lambda m: share(m["given"]["true"]["all"]["success"]), -0.2, BLUE, "true plan")
    bars(a, lambda m: share(m["given"]["moved"]["all"]["success"]), 0.2, RED, "moved plan")
    a.set(xticks=x, xticklabels=names, ylabel="% of 80 episodes", title="Task success")
    bars(b, lambda m: share(m["given"]["moved"]["all"]["outcome_3"]["followed"]), -0.2, RED, "3 cm")
    bars(b, lambda m: share(m["given"]["moved"]["all"]["outcome_5"]["followed"]), 0.2, BLUE, "5 cm")
    b.set(xticks=x, xticklabels=names, ylabel="% of 80 episodes", title="First event at the moved contact")
    f = [interval(m["f"]["all"]["f"]) for m in models.values()]
    c.errorbar(x, [t[0] for t in f], yerr=[[t[1] for t in f], [t[2] for t in f]], fmt="o", capsize=4, color="#34495e")
    c.axhline(0.5, color=RED, lw=1, ls="--")
    c.axhline(0.0, color=GREY, lw=0.8)
    c.set(xticks=x, xticklabels=names, title="Paired displacement f (mean, 95%)", ylabel="f")
    pose = summary.get("pose", {})
    for key, label, colour, dx in (("approach_err_deg", "approach direction", RED, -0.12),
                                   ("closing_err_deg", "closing line", BLUE, 0.12)):
        have = [lv for lv in LEVELS if lv in pose]
        v = [interval(pose[lv][key]) for lv in have]
        d.errorbar([LEVELS.index(lv) + dx for lv in have], [t[0] for t in v],
                   yerr=[[t[1] for t in v], [t[2] for t in v]], fmt="o", capsize=4, color=colour, label=label)
    d.axhline(20, color=GREY, lw=0.8, ls="--")
    d.set(xticks=x, xticklabels=names, ylabel="degrees", title="Angle error at the first event (true plan)")
    for ax in (a, b):
        ax.legend(frameon=False, fontsize=8)
    d.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "closed_loop.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="runs/affordance_module/s3_1_content_v1")
    parser.add_argument("--out", default="report/media/weekly_2026_12_07/affordance_content")
    args = parser.parse_args()
    root, out = W / args.root, REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    plot_openloop(root, out)
    plot_edits(root, out)
    plot_closed_loop(root, out)
    for name in ("openloop/openloop_summary.json", "edits/edit_summary.json", "closed_loop/closed_loop_summary.json"):
        shutil.copy(root / name, out / Path(name).name)
    print("figures in", out)


if __name__ == "__main__":
    main()
