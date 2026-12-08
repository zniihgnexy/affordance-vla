"""Figure 5: contact-point error of the three heads (cumulative distribution by part and object type, per object
category) and a gallery of the dense head's hits and misses with the kind of miss. Every target of the test split counts
in the denominator: a target the head never decoded is an error that never gets below any line."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from affordance_vla.affordance.lift import project
from affordance_vla.viz import draw
from affordance_vla.viz.bundle import HEADS, Bundle
from affordance_vla.viz.selection import type_of
from affordance_vla.viz.style import HEAD_COLOR, HEAD_LABEL, INK, MUTE, TRUTH

GRID_CM = np.linspace(0, 15, 301)
LINES_CM = (1, 2, 3)
PANELS = (
    ("all targets", None),
    ("drawer handles", "drawer_handle"),
    ("door handles", "door_handle"),
    ("knobs", "knob"),
    ("objects", "object"),
    ("faucet handles", "faucet_handle"),
)
FAIL_ORDER = ("hit", "position off", "depth wrong", "wrong target", "target missed")
FAIL_COLOR = {
    "hit": TRUTH,
    "position off": "#e0a82e",
    "depth wrong": "#d6432f",
    "wrong target": "#5668a8",
    "target missed": "#8d8d8d",
}


def split_rows(rows: pd.DataFrame, kind: str | None) -> pd.DataFrame:
    """Unseen kitchen + instance, except the faucet (one instance only): unseen kitchen."""
    if kind == "faucet_handle":
        r = rows[rows["split"] == "unseen_kitchen"]
    else:
        r = rows[rows["split"] == "unseen_both"]
    r = r.assign(type=[type_of(k) for k in r["kind"]])
    return r if kind is None else r[r["type"] == kind]


def cdf(err_m: pd.Series) -> np.ndarray:
    e = np.where(np.isfinite(err_m.to_numpy(float)), err_m.to_numpy(float), np.inf) * 100.0
    return (e[None, :] <= GRID_CM[:, None]).mean(axis=1)


def cdf_figure(rows: pd.DataFrame):
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.6), sharey=True)
    fig.subplots_adjust(hspace=0.32, wspace=0.08, left=0.06, right=0.99, top=0.87, bottom=0.09)
    for ax, (name, kind) in zip(axes.ravel(), PANELS):
        sub = split_rows(rows, kind)
        for head in HEADS:
            curves = []
            for seed, g in sub[sub["head"] == head].groupby("seed"):
                curves.append(cdf(g["contact_m"]))
                ax.plot(GRID_CM, curves[-1], color=HEAD_COLOR[head], lw=0.7, alpha=0.35)
            if curves:
                ax.plot(GRID_CM, np.mean(curves, axis=0), color=HEAD_COLOR[head], lw=2.2, label=HEAD_LABEL[head])
        for x in LINES_CM:
            ax.axvline(x, color=MUTE, lw=0.8, ls=":")
        n = sub[(sub["head"] == "dense") & (sub["seed"] == sub["seed"].min())].shape[0]
        ax.set_title(f"{name}  (n = {n})", loc="left", fontsize=9.5)
        ax.set_xlim(0, 15)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.2)
    for ax in axes[1]:
        ax.set_xlabel("3D contact error (cm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("share of targets within the error")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle(
        "Contact-point error, unseen kitchens and instances (faucet: unseen kitchens); dotted lines at 1, 2, 3 cm; "
        "thin = seeds, "
        "thick = mean.\nEvery target counts; a candidate is matched to a target only within 10 cm, "
        "so a curve ends at the share "
        "of targets that got any candidate within 10 cm",
        x=0.06,
        ha="left",
        fontsize=9.5,
        color=INK,
    )
    return fig


def category_figure(rows: pd.DataFrame, top: int = 10):
    sub = split_rows(rows, "object")
    cat = sub[(sub["head"] == "dense") & (sub["seed"] == 0)]["kind"].value_counts()
    cats = list(cat.index[:top])
    fig, ax = plt.subplots(figsize=(10.5, 3.4))
    w = 0.26
    for k, head in enumerate(HEADS):
        h = sub[sub["head"] == head]
        vals = [
            100 * (h[h["kind"] == c].groupby("seed")["found"].apply(lambda s: s.fillna(0).mean())).mean() for c in cats
        ]
        ax.bar(np.arange(len(cats)) + (k - 1) * w, vals, w, color=HEAD_COLOR[head], label=HEAD_LABEL[head])
    ax.set_xticks(np.arange(len(cats)))
    ax.set_xticklabels([f"{c.split(':')[1]}\n(n={cat[c]})" for c in cats], fontsize=8)
    ax.set_ylabel("3 cm hit rate (%)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(
        f"Objects: the {top} most frequent categories in the test split, mean of 3 seeds", loc="left", fontsize=9.5
    )
    ax.grid(axis="y", alpha=0.2)
    return fig


def failure_figure(rows: pd.DataFrame):
    sub = split_rows(rows, None)
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    for i, head in enumerate(HEADS):
        h = sub[sub["head"] == head]
        share = h["failure"].value_counts(normalize=True).reindex(FAIL_ORDER).fillna(0) * 100
        left = 0.0
        for f in FAIL_ORDER:
            ax.barh(i, share[f], left=left, color=FAIL_COLOR[f], label=f if i == 0 else None, height=0.62)
            if share[f] > 4:
                ax.text(left + share[f] / 2, i, f"{share[f]:.0f}", ha="center", va="center", color="white", fontsize=8)
            left += share[f]
    ax.set_yticks(range(len(HEADS)))
    ax.set_yticklabels([HEAD_LABEL[h] for h in HEADS])
    ax.invert_yaxis()
    ax.set_xlabel("% of the 541 test targets (3 seeds pooled)")
    ax.legend(ncol=5, frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    return fig


def _best_view(frame) -> int:
    named = frame.labels("dense")["named"]
    return int(np.argmax([named[v].max() for v in range(2)]))


CROP_PX = 38  # half-width of the gallery's zoom around the true contact (pixels of the 224 px image)


def gallery_figure(b: Bundle, seed: int = 0):
    hits, fails = b.by_role("gallery:hit"), b.by_role("gallery:fail")
    n = max(len(hits), len(fails))
    fig, axes = plt.subplots(2, n, figsize=(2.9 * n, 6.5), squeeze=False)
    fig.subplots_adjust(wspace=0.05, hspace=0.2, left=0.02, right=0.995, top=0.86, bottom=0.01)
    for r, frames in enumerate((hits, fails)):
        for c in range(n):
            ax = axes[r, c]
            ax.axis("off")
            if c >= len(frames):
                continue
            f = frames[c]
            v = _best_view(f)
            cands, sel, _ = f.decode("dense", seed)
            draw.show_image(ax, f.rgb[v])
            g = f.demo_grasp
            uv = project(f.cameras[v], np.asarray(g.point))[0][0]
            draw.draw_candidate(ax, f.cameras[v], g.point, g.closing, g.approach, TRUTH, marker_size=60)
            if cands:
                top = int(np.argmax(sel))
                near = int(np.argmin([np.linalg.norm(x.point - g.point) for x in cands]))
                for k, color in ((near, "#e0a82e"), (top, HEAD_COLOR["dense"])):
                    x = cands[k]
                    draw.draw_candidate(
                        ax, f.cameras[v], x.point, x.closing, x.approach, color, f"{x.confidence:.2f}", marker_size=44
                    )
            ax.set_xlim(uv[0] - CROP_PX, uv[0] + CROP_PX)
            ax.set_ylim(uv[1] + CROP_PX, uv[1] - CROP_PX)
            info = f.role
            err = (
                "no candidate within 10 cm"
                if info["contact_m"] is None
                else (
                    f"{100 * info['contact_m']:.1f} cm (along ray {100 * abs(info['along_ray_m']):.1f}, "
                    f"px {info['pixel_px']:.1f})"
                )
            )
            ax.set_title(
                f"{info['failure']}\n{err}\n{info['sample'].replace('target_', '')}",
                fontsize=7.6,
                loc="left",
                color=INK,
                linespacing=1.25,
            )
            ax.axis("on")
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(FAIL_COLOR[info["failure"]])
                s.set_linewidth(2.4)
    fig.suptitle(
        "Dense head, seed 0, zoom on the true contact: top row hits (within 3 cm), bottom row misses.\n"
        "green = truth, red = the candidate the instruction picks, amber = the candidate nearest to the truth "
        "(numbers: confidence)",
        x=0.02,
        ha="left",
        fontsize=9,
        color=INK,
    )
    return fig
