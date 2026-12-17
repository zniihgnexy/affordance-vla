"""AFFO-55 (S2-2) figures: open-loop gain of the four plan interfaces and their closed-loop follow rate.

Reads `q7/q7_summary.json` and `closed_loop/closed_loop_summary.json` from
`$W/runs/affordance_module/s2_2_injection_v1` and writes `q7_gain.png`, `closed_loop.png` and copies of the two
summaries to `--out` (default `report/media/weekly_2026_12_07/affordance_injection`, tracked).

  /data/xinyizheng/envs/starvla/bin/python scripts/rc365/s2_2_plot_injection.py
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
# route name, open-loop run, closed-loop model key
ROUTES = (("additive (R2)", "affo20_R2", "R2"), ("FiLM (F)", "s2_2_F", "F"),
          ("map token (M)", "s2_2_M", "M"), ("drawn on image (R3)", "affo20_R3", "R3"))
GREY, RED, BLUE = "#7f8c8d", "#c0392b", "#2e86c1"


def interval(entry: dict) -> tuple[float, float, float]:
    value = entry["value"] if "value" in entry else entry["mean"]
    return value, value - entry["low"], entry["high"] - value


def plot_q7(root: Path, out: Path) -> None:
    summary = json.loads((root / "q7/q7_summary.json").read_text())["checkpoints"]
    fig, axes = plt.subplots(1, len(ROUTES), figsize=(4.0 * len(ROUTES), 3.8), sharey=True)
    for ax, (name, run, _) in zip(axes, ROUTES):
        steps = sorted(int(k.rsplit("_", 1)[1]) for k in summary if k.rsplit("_", 1)[0] == run)
        for key, label, colour in (("real", "real other target", RED),
                                   ("control", "random direction, same size", GREY)):
            g = [interval(summary[f"{run}_{s}"]["gain"][key]["gamma"]) for s in steps]
            ax.errorbar(np.array(steps) / 1000, [x[0] for x in g], yerr=[[x[1] for x in g], [x[2] for x in g]],
                        marker="o", capsize=3, color=colour, label=label)
        ax.axhspan(0.7, 1.0, color="#27ae60", alpha=0.08)
        ax.axhspan(-0.1, 0.3, color=RED, alpha=0.06)
        ax.set(title=name, xlabel="training steps (k)", xticks=[x / 1000 for x in steps], ylim=(-0.1, 1.0))
    axes[0].set_ylabel("gain gamma (share of the label change realised)")
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "q7_gain.png", dpi=150)
    plt.close(fig)


def bars(ax, models: dict, getter, positions: np.ndarray, width: float, colour: str, label: str) -> None:
    values = [getter(m) for m in models.values()]
    ax.bar(positions, [v[0] * 100 for v in values], width, color=colour, label=label,
           yerr=[[v[1] * 100 for v in values], [v[2] * 100 for v in values]], capsize=2)


def share(entry: dict) -> tuple[float, float, float]:
    return interval({"value": entry["share"], "low": entry["low"], "high": entry["high"]})


def plot_closed_loop(root: Path, out: Path) -> None:
    models = json.loads((root / "closed_loop/closed_loop_summary.json").read_text())["models"]
    models = {name: models[key] for name, _, key in ROUTES if key in models}
    labels, x = list(models), np.arange(len(models))
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 4.2))
    bars(a, models, lambda m: share(m["given"]["moved"]["all"]["outcome_3"]["followed"]), x - 0.2, 0.4, RED, "3 cm")
    bars(a, models, lambda m: share(m["given"]["moved"]["all"]["outcome_5"]["followed"]), x + 0.2, 0.4, BLUE, "5 cm")
    a.set(xticks=x, xticklabels=labels, ylabel="% of 80 episodes", title="First event at the moved contact")
    a.legend(frameon=False, fontsize=8)
    f = [interval(m["f"]["all"]["f"]) for m in models.values()]
    b.errorbar(x, [v[0] for v in f], yerr=[[v[1] for v in f], [v[2] for v in f]], fmt="o", capsize=4, color="#34495e")
    b.axhline(0.5, color=RED, lw=1, ls="--")
    b.axhline(0.0, color=GREY, lw=0.8)
    b.set(xticks=x, xticklabels=labels, ylabel="f = displacement towards the moved contact / 10 cm",
          title="Paired displacement f (mean, 95%)")
    bars(c, models, lambda m: share(m["given"]["true"]["all"]["success"]), x - 0.2, 0.4, BLUE, "true plan")
    bars(c, models, lambda m: share(m["given"]["moved"]["all"]["success"]), x + 0.2, 0.4, RED, "moved plan")
    c.set(xticks=x, xticklabels=labels, ylabel="% of 80 episodes", title="Task success")
    c.legend(frameon=False, fontsize=8)
    for ax in (a, b, c):
        ax.tick_params(axis="x", labelrotation=15)
    fig.tight_layout()
    fig.savefig(out / "closed_loop.png", dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", default="runs/affordance_module/s2_2_injection_v1")
    parser.add_argument("--out", default="report/media/weekly_2026_12_07/affordance_injection")
    args = parser.parse_args()
    root, out = W / args.root, REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    plot_q7(root, out)
    plot_closed_loop(root, out)
    for name in ("q7/q7_summary.json", "closed_loop/closed_loop_summary.json"):
        shutil.copy(root / name, out / Path(name).name)
    print("figures in", out)


if __name__ == "__main__":
    main()
