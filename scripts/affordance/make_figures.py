"""S1-1: two charts of the round trip (median contact and closing-line error) from <run>/roundtrip_v1/rows.csv.

Samples where the true contact projects inside the target in at least one view (`on1`); parts one by one, objects
together. Dashed lines: the acceptance thresholds at pixel resolution (contact 0.5 cm, closing 3 deg).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

KINDS = ("drawer_handle", "door_handle", "knob", "faucet_handle", "objects")
LABELS = ("drawer", "door", "knob", "faucet", "objects (all)")
COLORS = {
    "pixel": "#355c7d",
    "pixel_1view": "#99b4c7",
    "pixel_3d": "#c06c84",
    "patch16": "#f8b195",
    "patch16_offset": "#6c5b7b",
}
NAMES = {
    "pixel": "pixel, 2 views",
    "pixel_1view": "pixel, best view only",
    "pixel_3d": "pixel, + 3D direction layer",
    "patch16": "16 px cells",
    "patch16_offset": "16 px cells + offset",
}


def load(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return [r for r in csv.DictReader(f) if r["views_on_target"] and float(r["views_on_target"]) >= 1]


def median(rows: list[dict], variant: str, kind: str, col: str) -> float:
    sel = [
        r
        for r in rows
        if r["variant"] == variant
        and ((r["category"].startswith("object:")) if kind == "objects" else r["category"] == kind)
    ]
    v = [float(r[col]) for r in sel if r[col] != ""]
    return float(np.median(v)) if v else float("nan")


def chart(rows, variants, col, scale, ylabel, threshold, title, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    w = 0.8 / len(variants)
    for i, v in enumerate(variants):
        y = [median(rows, v, k, col) * scale for k in KINDS]
        ax.bar(np.arange(len(KINDS)) + (i - (len(variants) - 1) / 2) * w, y, w, label=NAMES[v], color=COLORS[v])
    ax.axhline(threshold, ls="--", color="#444", lw=1)
    ax.text(len(KINDS) - 0.5, threshold, f" threshold {threshold:g}", va="bottom", ha="right", fontsize=8)
    ax.set_xticks(range(len(KINDS)), LABELS)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10, loc="left")
    ax.legend(fontsize=8, frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = load(Path(args.run) / "roundtrip_v1" / "rows.csv")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    chart(
        rows,
        ("pixel", "patch16", "patch16_offset"),
        "top_contact_m",
        100,
        "median contact error (cm)",
        0.5,
        "Round trip: 3D contact point, true map -> decode (contact seen in at least one view)",
        out / "roundtrip_contact.png",
    )
    chart(
        rows,
        ("pixel", "pixel_1view", "patch16_offset", "pixel_3d"),
        "top_closing_deg",
        1,
        "median closing-line error (deg)",
        3,
        "Round trip: undirected closing line (2D angle + depth vs. with a 3D direction layer)",
        out / "roundtrip_closing.png",
    )
    print("wrote", out)


if __name__ == "__main__":
    main()
