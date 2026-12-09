"""S2-1 step 8 (CPU): the figures of the weekly section from `eval/summary.json` and the overlays.

Writes to `--out` (default `report/media/weekly_2026_12_07/affordance_heads`): `hit_rates.png` (3 cm hit rate and
named-first rate per head, main test set, error bars = std over 3 seeds), `shortcut.png` (the same two rates on far30,
far15 and lead30) and `overlays/<head>_<type>_0.jpg` (the first overlay of every head and part / object type).

  python scripts/affordance/s2_1_figures.py --config configs/affordance/s2_1_heads.yaml
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

from affordance_vla.config import load_config  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
HEADS = ("regression", "grid", "dense")
COLORS = {"regression": "#99b4c7", "grid": "#c06c84", "dense": "#355c7d"}
TYPES = ("drawer_handle", "door_handle", "knob", "faucet_handle", "object")


def hit_rates(summary: dict, out: Path) -> None:
    main = summary["unseen_both"]
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2))
    for ax, (key, title) in zip(
        axes, (("hit@3cm", "contact within 3 cm of the truth"), ("named first", "named target ranked first"))
    ):
        for i, h in enumerate(HEADS):
            m = main[h][key]
            ax.bar(i, 100 * m["mean"], yerr=100 * m["std"], color=COLORS[h], capsize=3)
            ax.text(i, 100 * m["mean"] + 1.5, f"{100 * m['mean']:.1f}", ha="center", fontsize=8)
        ax.set_xticks(range(3), HEADS)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("%")
    chance = 100 * main["dense"]["chance"]["mean"]
    axes[1].axhline(chance, ls="--", c="k", lw=0.8)
    axes[1].text(2.4, chance + 1, "chance", fontsize=7, ha="right")
    fig.suptitle("Unseen kitchen + instance, far30 frame (541 frames)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "hit_rates.png", dpi=150)


def shortcut(summary: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 3.2))
    frames = ("far30", "far15", "lead30")
    labels = ("far30\n(30 cm)", "far15\n(15 cm)", "lead30\n(9 cm)")
    for j, (ax, title) in enumerate(zip(axes, ("3 cm hit rate", "named target ranked first"))):
        for h in HEADS:
            ax.plot(range(3), [100 * summary["shortcut"][f"{f}/{h}"][j] for f in frames], "o-", c=COLORS[h], label=h)
        ax.set_xticks(range(3), labels)
        ax.set_title(title, fontsize=9)
        ax.set_ylabel("%")
    axes[0].legend(fontsize=7)
    fig.suptitle("Heads trained on far30, tested on frames where the hand is nearer", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "shortcut.png", dpi=150)


def overlays(root: Path, out: Path) -> None:
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    for h in HEADS:
        for t in TYPES:
            Image.open(root / "overlays" / h / f"{t}_0.png").convert("RGB").save(
                out / "overlays" / f"{h}_{t}_0.jpg", quality=88
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--out", default="report/media/weekly_2026_12_07/affordance_heads")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    root = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla")) / cfg["out"]
    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    summary = json.loads((root / "eval" / "summary.json").read_text())
    hit_rates(summary, out)
    shortcut(summary, out)
    overlays(root, out)
    print("figures ->", out)


if __name__ == "__main__":
    main()
