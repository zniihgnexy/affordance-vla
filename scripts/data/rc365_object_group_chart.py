"""Bar chart of the number of grasp events per object group, pretrain against target (AFFO-36).

Reads the groups_*.json of scripts/data/rc365_object_groups.py (their `group_events`) and writes one PNG, one panel per
grouping rule. CPU only; needs matplotlib.

  /data/xinyizheng/envs/starvla/bin/python scripts/data/rc365_object_group_chart.py \\
      --config configs/rc365_interaction/group_chart.yaml
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from affordance_vla.config import load_config  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"
PRETRAIN, TARGET = "#2a6fbb", "#d9822b"
MIN_EVENTS = 30


def draw(ax, events: dict, title: str) -> None:
    names = sorted(events["pretrain"], key=lambda g: -events["pretrain"][g])
    x = np.arange(len(names))
    ax.bar(x - 0.2, [events["pretrain"][g] for g in names], 0.4, color=PRETRAIN, label="pretrain (library)")
    ax.bar(x + 0.2, [events["target"].get(g, 0) for g in names], 0.4, color=TARGET, label="target (query)")
    ax.axhline(MIN_EVENTS, color="k", ls=":", lw=1)
    ax.set_xticks(x, names, rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("grasp events", fontsize=8)
    ax.set_title(title, fontsize=9)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config if not Path(args.config).is_absolute() else args.config, args.set)
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    groups = {k: json.loads((work / p).read_text())["group_events"] for k, p in cfg["groups"].items()}
    ratios = [3, 1.3][: len(groups)]
    fig, axes = plt.subplots(1, len(groups), figsize=(7 * len(groups), 4.2), gridspec_kw={"width_ratios": ratios})
    for ax, (rule, events) in zip(np.atleast_1d(axes), groups.items()):
        draw(ax, events, f"events per group, rule: {rule} (dotted: {MIN_EVENTS} events)")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.tight_layout()
    out = REPO / cfg["out"] if not Path(cfg["out"]).is_absolute() else Path(cfg["out"])
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140)
    print(out)


if __name__ == "__main__":
    main()
