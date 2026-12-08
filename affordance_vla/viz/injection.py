"""Figure 7: (a) the four ways to give the policy a record or plan (where it enters, what it acts on), (b) the edit
effect: the same snapshot, the plan edited, and what the policy's 16-step action chunk does, drawn into the images.

`edit_effect_figure` needs only a Q7 bundle (`Bundle.q7()`), so it draws any run's snapshots and predictions in that
layout: S2-2's runs are drawn by exporting their directory with `q7_run` / `q7_ckpt` set (see the config)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from affordance_vla.viz import draw
from affordance_vla.viz.framed import FramedCameras
from affordance_vla.viz.style import FROZEN, INK, MUTE, TRAINED

MOTION_SCALE_M = 0.0108  # base-frame gripper displacement per unit of a translation action (AFFO-20, measured)
ROUTE_COLOR = {"A": "#2f7f9d", "F": "#8a5fb0", "M": "#c7752a", "D": "#4a9a5a"}
V_DEMO, V_REAL, V_CTRL0, V_CTRL1 = 0, 1, 2, 3  # the prediction variants of the Q7 files


def _box(ax, x, y, w, h, text, color="#ffffff", ec=MUTE, fs=8.2, bold=False, lw=1.0, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.012", fc=color, ec=ec, lw=lw))
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fs,
        fontweight="bold" if bold else None,
        color=tc,
        linespacing=1.2,
    )


def _arrow(ax, p, q, color=MUTE, lw=1.4, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(
        FancyArrowPatch(
            p,
            q,
            arrowstyle=style,
            mutation_scale=11,
            color=color,
            lw=lw,
            ls=ls,
            connectionstyle=f"arc3,rad={rad}",
            shrinkA=0,
            shrinkB=0,
        )
    )


def routes_figure():
    """The policy (QwenOFT: Qwen3-VL-4B + 16 action tokens + an MLP action head) and the four entry points."""
    fig, ax = plt.subplots(figsize=(13, 6.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ytok = 0.46
    _box(ax, 0.02, ytok, 0.13, 0.18, "3 camera images\n+ instruction", "#ffffff", fs=8.5)
    _box(
        ax,
        0.19,
        ytok,
        0.19,
        0.18,
        "Qwen3-VL-4B\nvision tower + language\nmodel (LoRA adapters)",
        FROZEN,
        fs=8.2,
        bold=True,
    )
    _box(
        ax,
        0.43,
        ytok,
        0.18,
        0.18,
        "hidden states of the\n16 action tokens\n[B, 16, H]",
        "#ffffff",
        fs=8.5,
        bold=True,
        lw=1.8,
    )
    _box(ax, 0.68, ytok, 0.12, 0.18, "MLP action head", TRAINED, fs=8.5, bold=True)
    _box(ax, 0.86, ytok, 0.12, 0.18, "action chunk\n16 steps x 12", "#ffffff", fs=8.5)
    for a_, b_ in ((0.15, 0.19), (0.38, 0.43), (0.61, 0.68), (0.80, 0.86)):
        _arrow(ax, (a_, ytok + 0.09), (b_, ytok + 0.09))
    _box(
        ax,
        0.26,
        0.9,
        0.46,
        0.085,
        "record or plan: 21 numbers in the base frame (contact, approach, closing line, motion, kind)",
        "#fff3d6",
        ec="#c9a227",
        fs=8.2,
    )
    # D: the plan drawn on the images
    _box(
        ax,
        0.02,
        0.72,
        0.17,
        0.13,
        "D  draw\nthe plan as a marker on the\ninput images",
        "#ffffff",
        ec=ROUTE_COLOR["D"],
        fs=7.9,
        lw=1.8,
        tc=ROUTE_COLOR["D"],
    )
    _arrow(ax, (0.26, 0.93), (0.19, 0.80), ROUTE_COLOR["D"], 1.8)
    _arrow(ax, (0.085, 0.72), (0.085, ytok + 0.18), ROUTE_COLOR["D"], 1.8)
    ax.text(0.10, 0.675, "changes pixels,\nbefore the vision tower", fontsize=7.2, color=ROUTE_COLOR["D"], va="center")
    # A and F: on the 16 action-token states
    _box(
        ax,
        0.44,
        0.72,
        0.075,
        0.1,
        "A  add\nMLP(plan)",
        "#ffffff",
        ec=ROUTE_COLOR["A"],
        fs=7.9,
        lw=1.8,
        tc=ROUTE_COLOR["A"],
    )
    _box(
        ax,
        0.535,
        0.72,
        0.1,
        0.1,
        "F  FiLM\n(1+\u03b3)\u00b7h + \u03b2",
        "#ffffff",
        ec=ROUTE_COLOR["F"],
        fs=7.9,
        lw=1.8,
        tc=ROUTE_COLOR["F"],
    )
    for x, c in ((0.4775, "A"), (0.585, "F")):
        _arrow(ax, (x, 0.9), (x, 0.82), ROUTE_COLOR[c], 1.6)
        _arrow(ax, (x, 0.72), (x - (0.4775 - 0.50 if c == "A" else 0.0), ytok + 0.18), ROUTE_COLOR[c], 1.8)
    ax.text(
        0.655,
        0.77,
        "A: one vector per sample added to every token;\nF: a scale and a shift per channel.\n"
        "Both from the plan; the last layer starts at\n"
        "zero, so the model starts as the base model",
        fontsize=7.2,
        color=MUTE,
        va="center",
    )
    # M: map tokens
    _box(
        ax,
        0.29,
        0.14,
        0.19,
        0.2,
        "M  map token\nplan -> Gaussian maps on the 8x8\nvisual-token grid of each view\n-> top-4 tokens per view",
        "#ffffff",
        ec=ROUTE_COLOR["M"],
        fs=7.7,
        lw=1.8,
        tc=ROUTE_COLOR["M"],
    )
    _box(
        ax,
        0.54,
        0.14,
        0.19,
        0.2,
        "cross-attention from the\n16 action tokens to the\nchosen tokens\n(output layer starts at zero)",
        "#ffffff",
        ec=ROUTE_COLOR["M"],
        fs=7.7,
        lw=1.8,
        tc=ROUTE_COLOR["M"],
    )
    _arrow(ax, (0.405, 0.9), (0.405, 0.34), ROUTE_COLOR["M"], 1.5, ls="--")
    _arrow(ax, (0.27, ytok), (0.33, 0.34), ROUTE_COLOR["M"], 1.5)
    ax.text(
        0.255, 0.40, "last-layer\nvisual-token states", ha="right", va="center", fontsize=7.2, color=ROUTE_COLOR["M"]
    )
    _arrow(ax, (0.48, 0.24), (0.54, 0.24), ROUTE_COLOR["M"], 1.6)
    _arrow(ax, (0.60, 0.34), (0.55, ytok), ROUTE_COLOR["M"], 1.8)
    ax.text(
        0.745,
        0.24,
        "no plan vector reaches the model:\nonly the map path is measured",
        fontsize=7.2,
        color=ROUTE_COLOR["M"],
        va="center",
    )
    ax.text(
        0.02,
        0.02,
        "A, F and M change the 16 action-token states where the head reads them (last layer); D changes the pixels. "
        "Sources: affordance_vla/heads/rc365_plan_interface.py (A), rc365_injection.py (F, M); "
        "D = the plan drawn by the AFFO-20 projection code.",
        fontsize=7.4,
        color=MUTE,
        va="bottom",
    )
    return fig


def chunk_path(start: np.ndarray, chunk: np.ndarray) -> np.ndarray:
    """(17, 3) the gripper positions a normalised chunk's translation asks for, from `start` (base frame, metres)."""
    return np.asarray(start, float) + np.vstack(
        [np.zeros(3), np.cumsum(np.asarray(chunk, float)[:, :3] * MOTION_SCALE_M, axis=0)]
    )


def snapshot_gamma(
    pred: np.ndarray, label_change: np.ndarray, mask: np.ndarray, edit: int, after: int
) -> tuple[float, float]:
    """(gamma, cosine) of one snapshot: the share of the intended change that the policy's change realises."""
    dp = (pred[after] - pred[V_DEMO])[mask[edit]]
    dl = label_change[edit][mask[edit]]
    dot = float(dp @ dl)
    return dot / max(float(dl @ dl), 1e-12), dot / max(float(np.linalg.norm(dp) * np.linalg.norm(dl)), 1e-12)


def _plot(ax, proj, path: np.ndarray, seen: list, **kw) -> None:
    uv, z = proj(path)
    ok = np.isfinite(uv).all(1) & (z > 0)
    ax.plot(uv[ok, 0], uv[ok, 1], **kw)
    seen.append(uv[ok])


def _zoom(ax, seen: list, size: int, margin: float = 0.35, min_half: float = 22.0) -> None:
    """Crop the panel to a square around everything drawn (the chunks are only a few centimetres long)."""
    pts = np.concatenate([p for p in seen if len(p)])
    lo, hi = pts.min(0), pts.max(0)
    c, half = (lo + hi) / 2, max(float(np.max(hi - lo)) / 2 * (1 + margin), min_half)
    c = np.clip(c, half, size - half) if 2 * half < size else np.array([size / 2, size / 2])
    ax.set_xlim(c[0] - half, c[0] + half)
    ax.set_ylim(c[1] + half, c[1] - half)


def _inside(uv: np.ndarray, size: int) -> bool:
    return bool(np.isfinite(uv).all() and (uv >= 0).all() and (uv < size).all())


def _say_what_is_outside(ax, points: dict, size: int) -> None:
    """Write on the panel which of the points are not in this view (nothing is left unexplained)."""
    out = [
        f"{n} ({uv[0]:.0f}, {uv[1]:.0f}) px" if np.isfinite(uv).all() else f"{n} (behind the camera)"
        for n, uv in points.items()
        if not _inside(uv, size)
    ]
    if out:
        ax.text(
            0.03,
            0.97,
            "outside this view:\n" + "\n".join(out),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7.4,
            color="white",
            zorder=9,
            bbox={"fc": "#1d2433", "ec": "none", "alpha": 0.8},
        )


def edit_effect_figure(q7: dict, cams: FramedCameras, picks: list[int] | None = None, run_label: str = "R2 (S1-2)"):
    """Rows: snapshots; columns: view 0 / view 1 of the policy's images. In each: grey dotted = the demonstrated chunk,
    blue = the policy given the demonstrated plan, red = the policy given the plan edited to another target (dashed:
    what the edit should give), orange = the policy given a random-direction edit of the same size (the control)."""
    a, meta = q7["arrays"], q7["meta"]
    frame = meta["frame"]  # the frame of gripper, contacts and chunks; `cams.project` refuses another frame
    picks = picks if picks is not None else list(range(len(a["chunk"])))
    fig, axes = plt.subplots(len(picks), 2, figsize=(7.4, 3.4 * len(picks)), squeeze=False)
    fig_h = 3.4 * len(picks)
    fig.subplots_adjust(wspace=0.03, hspace=0.22, left=0.01, right=0.995, top=1 - 1.0 / fig_h, bottom=0.01)
    for r, k in enumerate(picks):
        pred, g0 = a["pred"][k], a["gripper"][k]
        label_path = chunk_path(g0, a["chunk"][k] + a["label_change"][k, 0])
        gam, cos = snapshot_gamma(pred, a["label_change"][k], a["mask"][k], 0, V_REAL)
        cgam = [snapshot_gamma(pred, a["label_change"][k], a["mask"][k], e + 1, V_CTRL0 + e)[0] for e in range(2)]
        for v in range(2):
            ax = axes[r, v]
            draw.show_image(ax, a["images"][k, v])
            seen = []

            def proj(pts, v=v):
                return cams.project(v, pts, frame)

            _plot(
                ax,
                proj,
                chunk_path(g0, a["chunk"][k]),
                seen,
                color="#e8e8e8",
                ls=":",
                lw=1.6,
                label="demonstrated chunk",
            )
            for e, c in enumerate(a["contact"][k][1:]):
                _plot(ax, proj, chunk_path(g0, pred[V_CTRL0 + e]), seen, color="#e8a13a", lw=1.4, alpha=0.95)
                uv = proj(c[None])[0][0]
                ax.scatter(*uv, marker="x", s=36, color="#e8a13a", zorder=6)
                seen.append(uv[None])
            _plot(
                ax, proj, chunk_path(g0, pred[V_DEMO]), seen, color="#6fa8ff", lw=2.0, label="policy, demonstrated plan"
            )
            _plot(ax, proj, label_path, seen, color="#ff5a4a", ls="--", lw=1.4, label="what the edit should give")
            _plot(ax, proj, chunk_path(g0, pred[V_REAL]), seen, color="#ff5a4a", lw=2.2, label="policy, edited plan")
            uv = proj(a["contact"][k, 0][None])[0][0]
            ax.scatter(*uv, marker="X", s=70, color="#ff5a4a", edgecolors="white", linewidths=0.8, zorder=7)
            uv0 = proj(g0[None])[0][0]
            ax.scatter(*uv0, s=36, facecolors="none", edgecolors="cyan", linewidths=1.4, zorder=7)
            seen += [uv[None], uv0[None]]
            size = a["images"].shape[2]
            _zoom(ax, seen, size)
            _say_what_is_outside(ax, {"gripper": uv0, "plan contact": uv}, size)
        s = meta["snapshots"][k]
        axes[r, 0].set_title(
            f"{s['task']}, episode {s['episode']}, step {s['step']}\nview {'LR'[0]}", loc="left", fontsize=8.2
        )
        axes[r, 1].set_title(
            f"gamma {gam:.2f}, cosine {cos:.2f}  (controls: {cgam[0]:.2f}, {cgam[1]:.2f})\nview R",
            loc="left",
            fontsize=8.2,
        )
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, fontsize=7.6, bbox_to_anchor=(0.5, 1 - 0.3 / fig_h))
    fig.suptitle(
        f"{run_label}: the same snapshot, the plan edited; cyan ring = gripper now, X = the plan's new contact "
        f"(orange x = control contacts)",
        y=1 - 0.02 / fig_h * 3.4,
        fontsize=8.5,
        color=INK,
    )
    return fig


def gain_figure(q7: dict, step: int = 12000):
    """The summary of Q7: share of the intended change realised (gamma): real edit, random control, blank images."""
    runs = {k: v for k, v in q7["summary"]["checkpoints"].items() if k.endswith(f"_{step}")}
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    names = list(runs)
    for i, (key, label, color) in enumerate(
        (
            ("real", "real edit", "#d6432f"),
            ("control", "random control", "#e8a13a"),
            ("blank_real", "real edit, images grey", "#9aa3b5"),
        )
    ):
        vals = [runs[n]["gain"][key]["gamma"] for n in names]
        lo = [v["value"] - v["low"] for v in (runs[n]["gain"][key]["gamma"] for n in names)]
        hi = [v["high"] - v["value"] for v in (runs[n]["gain"][key]["gamma"] for n in names)]
        ax.bar(
            np.arange(len(names)) + (i - 1) * 0.26,
            [v["value"] for v in vals],
            0.26,
            color=color,
            label=label,
            yerr=[lo, hi],
            error_kw={"lw": 0.9, "capsize": 2},
        )
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels([n.replace("affo20_", "").replace(f"_{step}", "") for n in names])
    ax.set_ylabel("gamma (share of the intended change)")
    ax.set_ylim(0, 0.8)
    ax.legend(frameon=False, fontsize=7.5)
    ax.grid(axis="y", alpha=0.2)
    ax.set_title(
        f"S1-2 Q7, 93 snapshots, checkpoint at {step} steps, 95% interval over episodes", loc="left", fontsize=8.5
    )
    return fig
