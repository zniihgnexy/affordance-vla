"""Thumbnail pages and the summary page of the S5-2 review pack (AFFO-71; review standard v1 sections 3 and 4).

`thumb_page`: every frame of a cell as a crop of view 0 around the target, true contact green, the main tier's contact
red, the frame's border = its class (green hit <= 3 cm, amber offset 3-10 cm, red wrong > 10 cm or no answer).
`summary_page`: per cell and tier the 3 cm hit rate (Wilson 95 % interval) and the three-class counts, the paired
difference to the S3-2 head with its bootstrap interval (scores.json), the pass line, and the failure types.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from affordance_vla.affordance.lift import project
from affordance_vla.affordance.schema import Camera
from affordance_vla.viz.s5_failure import TYPES
from affordance_vla.viz.s5_pages import CLASS_COLOR, MODEL, TRUTH
from affordance_vla.viz.style import INK, MUTE, save, setup

TIER_LABEL = {
    "b_geo": "B-geo (main)",
    "b_oracle": "B-oracle (upper bound)",
    "s32": "S3-2 head",
    "roundtrip": "truth-map round trip",
}
TIER_COLOR = {"b_geo": MODEL, "b_oracle": "#8c1d10", "s32": "#5668a8", "roundtrip": "#8d8d8d"}
CROP = 26  # half-width of a thumbnail crop, pixels of the 224 px view


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def best_view(frame: dict, truth_point) -> int:
    """The view in which the true contact projects nearest the image centre (thumbnails crop around it)."""
    dist = []
    for v in range(len(frame["rgb"])):
        cam = Camera("v", frame["K"][v], frame["T"][v], frame["rgb"][v].shape[:2])
        uv, z = project(cam, np.asarray(truth_point)[None])
        dist.append(np.linalg.norm(uv[0] - 112.0) if np.isfinite(uv).all() and z[0] > 0 else np.inf)
    return int(np.argmin(dist))


def thumb_page(path, cell: str, items: list[dict], head: list[str], cols: int = 10):
    """`items`: dicts with name, rgb (224, 224, 3), K, T, truth (3,), pred (3,) or None, cls, error_cm."""
    setup()
    rows = -(-len(items) // cols)
    fig, axs = plt.subplots(rows, cols, figsize=(1.7 * cols, 1.95 * rows + 0.8))
    for ax in np.ravel(axs):
        ax.axis("off")
    for ax, it in zip(np.ravel(axs), items):
        cam = Camera("v", it["K"], it["T"], it["rgb"].shape[:2])
        uv, _ = project(cam, np.asarray(it["truth"])[None])
        c = np.nan_to_num(uv[0], nan=112.0)
        ax.imshow(it["rgb"], interpolation="bilinear")
        ax.set_xlim(c[0] - CROP, c[0] + CROP)
        ax.set_ylim(c[1] + CROP, c[1] - CROP)
        ax.scatter(*c, s=26, color=TRUTH, edgecolors="white", linewidths=0.6, zorder=4)
        if it["pred"] is not None:
            pu, _ = project(cam, np.asarray(it["pred"])[None])
            if np.isfinite(pu).all():
                ax.scatter(*pu[0], s=26, color=MODEL, edgecolors="white", linewidths=0.6, zorder=5)
        ax.axis("on")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(CLASS_COLOR[it["cls"]])
            s.set_linewidth(3)
        err = "no answer" if not np.isfinite(it["error_cm"]) else f"{it['error_cm']:.1f} cm"
        ax.set_title(f"{it['name'].rsplit('_', 1)[1]}  {err}", fontsize=7.5, color=INK)
    fig.suptitle(head[0], x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, 0.955 - 0.0, head[1], fontsize=8, color=MUTE, ha="left")
    return save(fig, path)


def _bars(ax, cells: dict, tiers: list[str], what: str) -> None:
    width = 0.8 / len(tiers)
    for j, t in enumerate(tiers):
        for i, cell in enumerate(cells):
            s = cells[cell]["summary"].get(t)
            if s is None:
                continue
            n = s["n"]
            k = s["counts"]["hit"] if what == "hit" else s["counts"]["wrong"]
            lo, hi = wilson(k, n)
            x = i + (j - (len(tiers) - 1) / 2) * width
            ax.bar(x, k / n, width * 0.92, color=TIER_COLOR[t], label=TIER_LABEL[t] if i == 0 else None)
            ax.errorbar(x, k / n, yerr=[[max(k / n - lo, 0.0)], [max(hi - k / n, 0.0)]], color=INK, lw=1, capsize=2)
            ax.text(x, hi + 0.015, f"{k}/{n}", ha="center", fontsize=7)
    ax.set_xticks(range(len(cells)), list(cells))
    ax.set_ylim(0, 1.3)
    ax.set_title("3 cm hit rate (Wilson 95 %)" if what == "hit" else "wrong target > 10 cm or no answer", loc="left")


def _stack(ax, cells: dict, tiers: list[str]) -> None:
    labels = []
    for cell in cells:
        for t in tiers:
            s = cells[cell]["summary"].get(t)
            if s is None:
                continue
            c = s["counts"]
            ax.barh(len(labels), c["hit"], color=CLASS_COLOR["hit"])
            ax.barh(len(labels), c["offset"], left=c["hit"], color=CLASS_COLOR["offset"])
            ax.barh(len(labels), c["wrong"], left=c["hit"] + c["offset"], color=CLASS_COLOR["wrong"])
            ax.text(c["hit"] / 2, len(labels), str(c["hit"]), ha="center", va="center", color="white", fontsize=7)
            labels.append(f"{cell}  {TIER_LABEL[t]}")
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_title("three classes: hit <= 3 cm | offset 3-10 cm | wrong > 10 cm (frames)", loc="left")


def _paired(ax, cells: dict, tiers: list[str], reference: str) -> None:
    ys, labels = [], []
    for cell in cells:
        for t in tiers:
            d = cells[cell]["paired"].get(t, {}).get("hit")
            if d is None or t == reference:
                continue
            y = len(ys)
            ax.errorbar(
                100 * d["diff"],
                y,
                xerr=[[100 * (d["diff"] - d["lo"])], [100 * (d["hi"] - d["diff"])]],
                fmt="o",
                color=TIER_COLOR[t],
                capsize=3,
            )
            ax.text(
                100 * d["hi"] + 1.5,
                y,
                f"{100 * d['diff']:+.1f} [{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}]",
                va="center",
                fontsize=7,
            )
            ys.append(y)
            labels.append(f"{cell}  {TIER_LABEL[t]}")
    ax.axvline(0, color=MUTE, lw=0.8)
    ax.set_yticks(ys, labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(-5, 160)
    ax.set_title(f"paired difference in 3 cm hit rate vs {TIER_LABEL[reference]} (points, 95 % bootstrap)", loc="left")


def summary_page(path, scores: dict, failures: dict, tiers: list[str], reference: str, head: list[str]):
    setup()
    cells = scores["cells"]
    fig = plt.figure(figsize=(16, 13))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.05], hspace=0.5, wspace=0.35, top=0.9, bottom=0.04)
    _bars(fig.add_subplot(gs[0, 0]), cells, tiers, "hit")
    fig.axes[-1].legend(fontsize=7, loc="upper left", ncol=2)
    _bars(fig.add_subplot(gs[0, 1]), cells, tiers, "wrong")
    _stack(fig.add_subplot(gs[1, 0]), cells, tiers)
    _paired(fig.add_subplot(gs[1, 1]), cells, tiers, reference)
    ax = fig.add_subplot(gs[2, 0])
    ax.axis("off")
    pl = next(iter(scores["cells"][scores["pass_cell"]]["pass_line"].values()))
    lines = [f"pass line (M_tall_thin): 3 cm hit >= {pl['hit3_min']:.0%} AND wrong target <= {pl['wrong_max']:.0%}"]
    for t in tiers:
        s = cells[scores["pass_cell"]]["summary"].get(t)
        r = cells[scores["pass_cell"]]["pass_line"].get(t)
        if s and r:
            lines.append(
                f"{TIER_LABEL[t]:28s} hit {s['hit3_rate']:.1%}  wrong {s['wrong_rate']:.1%}  "
                f"-> {'PASS' if r['passed'] else 'NOT PASSED'}"
            )
    ax.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=8.6, color=INK)
    ax = fig.add_subplot(gs[2, 1])
    ax.axis("off")
    out = ["B-geo, frames that are not a hit (rules fixed before scoring)"]
    out.append(f"{'type':36s}" + "".join(f"{c:>13s}" for c in failures))
    for ty in TYPES:
        out.append(f"{ty:36s}" + "".join(f"{failures[c].get(ty, 0):>13d}" for c in failures))
    ax.text(0, 1, "\n".join(out), va="top", family="monospace", fontsize=8.2, color=INK)
    fig.suptitle(head[0], x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK, y=0.985)
    fig.text(0.01, 0.945, head[1], fontsize=8.5, color=MUTE)
    return save(fig, path)
