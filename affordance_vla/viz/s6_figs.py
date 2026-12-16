"""Figures of the S6-1 truth audit (AFFO-82; matplotlib, Agg). Every function draws from files of the S6-1 run; nothing is simulated."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from affordance_vla.affordance.category_map import window_by_robot  # noqa: E402
from affordance_vla.affordance.s6_audit import load, mug_fit, to_body  # noqa: E402
from affordance_vla.affordance.s6_truth import aligned_frame, carried_on, geometry  # noqa: E402

WALL, HANDLE, OLD, NEW, ROUTE_B, HEAD2D, ROUTE_A = "#b9b4aa", "#2b6cb0", "#c53030", "#2f855a", "#dd6b20", "#6b46c1", "#975a16"
INK = "#1a202c"
FAR_M = 0.15  # readings farther than this from the v2 truth are listed, not drawn
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#4a5568", "axes.titleweight": "bold", "axes.titlesize": 11})


def _record_point(path: Path) -> np.ndarray | None:
    rec = json.loads(path.read_text()).get("record")
    if not rec:
        return None
    return np.asarray(next(g for g in rec["grasps"] if g["id"] == rec["selected"])["point"], float)


def distribution(audit: dict, out: Path, flag_cm: float, accept_cm: float) -> None:
    """Fig 1: where the old truth point lies, frame by frame. Left: distance to the nearest handle point; right: the old frame's
    axis error against the azimuth of the truth point round the body."""
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.25, 1]})
    for k, cell in enumerate(("M_seen", "M_tall_thin")):
        rows = [v for v in audit.values() if v["cell"] == cell]
        d = np.array([v["to_handle_cm"] for v in rows])
        x = k + np.linspace(-0.32, 0.32, len(rows))
        rng = np.random.default_rng(3)
        colour = np.where(d > flag_cm, OLD, np.where(d > accept_cm, ROUTE_B, HANDLE))
        ax[0].scatter(x + rng.uniform(-0.01, 0.01, len(x)), d, s=34, c=colour, edgecolor="white", linewidth=0.6, zorder=3)
        ax[0].text(k, -0.55, f"{(d > flag_cm).sum()} of {len(d)} off the handle", ha="center", va="top", color=OLD, fontsize=10.5, fontweight="bold")
    ax[0].axhline(flag_cm, color=OLD, lw=1, ls="--"), ax[0].axhline(accept_cm, color=ROUTE_B, lw=1, ls=":")
    ax[0].text(1.5, flag_cm + 0.08, "1.0 cm: a new truth is made", color=OLD, ha="right", fontsize=9)
    ax[0].text(1.5, accept_cm - 0.28, "0.5 cm: on the handle", color=ROUTE_B, ha="right", fontsize=9)
    ax[0].set_xticks([0, 1], ["M_seen (60 frames)", "M_tall_thin (60 frames)"]), ax[0].set_xlim(-0.6, 1.6), ax[0].set_ylim(-1.3, 4.6)
    ax[0].set_ylabel("old truth point to the nearest handle point (cm)"), ax[0].set_title("The old truth is on the handle, except in 15 of 120 frames")
    ax[0].grid(axis="y", color="#e2e8f0"), ax[0].set_axisbelow(True)
    for v in audit.values():
        bad = v["to_handle_cm"] > flag_cm
        ax[1].scatter(v["old_frame_axis_error_deg"], abs(v["azimuth_diff_deg"]), s=34, c=OLD if bad else HANDLE, alpha=0.8, edgecolor="white", linewidth=0.5, zorder=3)
    ax[1].set_xlabel("old frame's x axis vs the handle (degrees)"), ax[1].set_ylabel("truth point round the body from the handle (degrees)")
    ax[1].set_title("Not a frame error: the frame is within 15° of the handle")
    ax[1].grid(color="#e2e8f0"), ax[1].set_axisbelow(True), ax[1].set_xlim(0, 35), ax[1].set_ylim(0, 70)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def _top_and_unrolled(ax_top, ax_un, g: dict, fit, points: dict[str, tuple[np.ndarray, str, str, int]], note: str = "") -> None:
    p = g["dense_points"]
    h, d, az = fit.coords(p)
    m = fit.handle_mask(p)
    xy = p @ np.stack([fit.e1, fit.e2]).T - fit.centre2d
    ax_top.scatter(xy[~m, 0] * 100, xy[~m, 1] * 100, s=0.4, c=WALL, rasterized=True)
    ax_top.scatter(xy[m, 0] * 100, xy[m, 1] * 100, s=0.7, c=HANDLE, rasterized=True)
    ax_un.scatter(az[~m], h[~m] * 100, s=0.4, c=WALL, rasterized=True)
    ax_un.scatter(az[m], h[m] * 100, s=0.7, c=HANDLE, rasterized=True)
    for label, (pt, colour, marker, size) in points.items():
        b = to_body(g, pt)
        bxy = b @ np.stack([fit.e1, fit.e2]).T - fit.centre2d
        bh, _, baz = fit.coords(b)
        ax_top.plot(bxy[0] * 100, bxy[1] * 100, marker, color=colour, ms=size, mec="white", mew=1.2, label=label, zorder=5)
        ax_un.plot(baz[0], bh[0] * 100, marker, color=colour, ms=size, mec="white", mew=1.2, zorder=5)
    ax_top.set_aspect("equal"), ax_top.set_xlabel("cm (old frame's x axis →)"), ax_top.set_ylabel("cm")
    ax_un.set_xlabel("azimuth round the body (degrees, 0 = old frame's x axis)"), ax_un.set_ylabel("height (cm)"), ax_un.set_xlim(-180, 180)
    ax_un.axvline(fit.handle_azimuth_deg, color=HANDLE, lw=0.8, ls=":")


def example(g: dict, fit, model, tree, points: dict, audit_row: dict, new_row: dict, out: Path, name: str) -> None:
    """Fig 2: one frame in four panels: the mug from above, unrolled, the category score round the body, and the numbers."""
    geom = geometry(g)
    ref = points["v2 truth"][0]
    far = {k: 100 * float(np.linalg.norm(v[0] - ref)) for k, v in points.items() if np.linalg.norm(v[0] - ref) > FAR_M}
    points = {k: v for k, v in points.items() if k not in far}  # a reading metres away would flatten the mug in panels A and B
    fig = plt.figure(figsize=(14.5, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.9], width_ratios=[1, 1.35], hspace=0.32, wspace=0.22)
    a, b, c, t = (fig.add_subplot(gs[i, j]) for i, j in ((0, 0), (0, 1), (1, 1), (1, 0)))
    _top_and_unrolled(a, b, g, fit, points)
    a.set_title("A  The mug from above"), b.set_title("B  The mug unrolled: handle (blue) and the readings")
    a.legend(loc="upper left", fontsize=9, frameon=True)
    # C: the score of the category field on the surface points, by azimuth
    frame_old = aligned_frame(model, geom, 0.0)
    carried = carried_on(model, geom, frame_old, tree)
    windowed = window_by_robot(carried, frame_old, geom.robot_in_body(), True)
    _, _, az_s = fit.coords(geom.surface.points)
    on = fit.handle_mask(geom.surface.points)
    c.scatter(az_s[~on], carried.score[~on], s=7, c=WALL, label="body, whole field")
    c.scatter(az_s[~on & (windowed.score > 0)], windowed.score[~on & (windowed.score > 0)], s=7, c=OLD, label="body, kept by the old robot window")
    c.scatter(az_s[on], carried.score[on], s=9, c=HANDLE, label="handle")
    c.set_xlim(-180, 180), c.set_xlabel("azimuth round the body (degrees)"), c.set_ylabel("score of the category field")
    top = int(np.argmax(np.where(~on, carried.score, -1)))
    c.annotate("old truth: score 1.00", (az_s[top], carried.score[top]), (az_s[top] - 95, 0.88), arrowprops={"arrowstyle": "->", "color": OLD}, color=OLD, fontsize=9.5)
    best = int(np.argmax(np.where(on, carried.score, -1)))
    c.annotate(f"best on the handle (old frame): {carried.score[best]:.2f}", (az_s[best], carried.score[best]), (az_s[best] - 60, 0.6), arrowprops={"arrowstyle": "->", "color": HANDLE}, color=HANDLE, fontsize=9.5)
    c.set_title("C  Why: the ring map scores the body wall higher than this handle"), c.legend(fontsize=9, loc="upper right", bbox_to_anchor=(1.0, 1.0))
    c.grid(color="#e2e8f0"), c.set_axisbelow(True)
    t.axis("off")
    lines = [
        ("frame", name, INK),
        ("old truth to the handle", f"{audit_row['to_handle_cm']:.2f} cm ({audit_row['azimuth_diff_deg']:+.0f}° round)", OLD),
        ("new truth to the handle", f"{new_row['to_handle_cm']:.2f} cm ({new_row['azimuth_diff_deg']:+.0f}° round)", NEW),
        ("old frame's axis vs the handle", f"{audit_row['old_frame_axis_error_deg']:.0f}°", INK),
        ("category score: body / handle", f"{new_row['field_peak_all']:.2f} / {new_row['field_peak_on_handle']:.2f}", INK),
        ("truth moved by", f"{new_row['moved_cm']:.1f} cm", INK),
        ("closing / approach turned by", f"{new_row['closing_change_deg']:.0f}° / {new_row['approach_change_deg']:.0f}°", INK),
        *[(f"{k} (not drawn)", f"{v:.0f} cm from the v2 truth", INK) for k, v in far.items()],
    ]
    for i, (k, v, colour) in enumerate(lines):
        t.text(0.0, 0.93 - i * 0.115, k, fontsize=10, color="#4a5568", va="top"), t.text(0.62, 0.93 - i * 0.115, v, fontsize=10.5, color=colour, fontweight="bold", va="top")
    t.set_title("D  The numbers of this frame", loc="left")
    fig.savefig(out, dpi=135, bbox_inches="tight")
    plt.close(fig)


def scores(rescore: dict, out: Path) -> None:
    """Fig 3: the offline classes of every method under the old and the v2 truth, M_tall_thin and M_seen."""
    names = [("head2d", "2D head"), ("pointmap_main", "route A main"), ("b_geo", "route B (B-geo)"), ("b_oracle", "B-oracle"), ("s32", "S3-2 head")]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    colours = {"hit": "#2f855a", "offset": "#ecc94b", "wrong": "#c53030"}
    for ax, cell in zip(axes, ("M_tall_thin", "M_seen")):
        entry = rescore["cells"][cell]["methods"]
        for i, (key, label) in enumerate(names):
            for j, version in enumerate(("old", "new")):
                counts = entry[key][version]["counts"]
                left = 0
                for cls in ("hit", "offset", "wrong"):
                    ax.barh((len(names) - 1 - i) * 2.6 + (1 - j), counts[cls], left=left, color=colours[cls], edgecolor="white", height=0.9)
                    if counts[cls] >= 4:
                        ax.text(left + counts[cls] / 2, (len(names) - 1 - i) * 2.6 + (1 - j), str(counts[cls]), ha="center", va="center", color="white" if cls != "offset" else INK, fontsize=9)
                    left += counts[cls]
                ax.text(61, (len(names) - 1 - i) * 2.6 + (1 - j), "old truth" if version == "old" else "v2 truth", va="center", fontsize=8.5, color="#4a5568")
        ax.set_yticks([(len(names) - 1 - i) * 2.6 + 0.5 for i in range(len(names))], [n for _, n in names])
        ax.axvline(30, color=INK, lw=0.8, ls=":"), ax.set_xlim(0, 72), ax.set_xlabel("frames out of 60")
        ax.set_title(f"{cell}: hit ≤ 3 cm / offset 3–10 cm / wrong > 10 cm")
        ax.text(30.6, 12.4, "50 % of the frames (the hit line)", fontsize=8.5, color=INK), ax.set_ylim(-1.0, 13.2)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)


def appendix_grid(frames: list[tuple[str, dict, object, np.ndarray, np.ndarray]], out: Path) -> None:
    """Appendix: every problem frame as a small top view: old truth (red), new truth (green)."""
    cols = 5
    rows = int(np.ceil(len(frames) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 3.1 * rows))
    for ax, (name, g, fit, old, new) in zip(axes.ravel(), frames):
        p = g["dense_points"]
        m = fit.handle_mask(p)
        xy = p @ np.stack([fit.e1, fit.e2]).T - fit.centre2d
        ax.scatter(xy[~m, 0] * 100, xy[~m, 1] * 100, s=0.3, c=WALL, rasterized=True)
        ax.scatter(xy[m, 0] * 100, xy[m, 1] * 100, s=0.5, c=HANDLE, rasterized=True)
        for pt, colour, mk in ((old, OLD, "*"), (new, NEW, "D")):
            b = to_body(g, pt) @ np.stack([fit.e1, fit.e2]).T - fit.centre2d
            ax.plot(b[0] * 100, b[1] * 100, mk, color=colour, ms=11 if mk == "*" else 7, mec="white", mew=1)
        ax.set_aspect("equal"), ax.set_title(name.replace("M_", "").replace("_thin", "-thin"), fontsize=9), ax.tick_params(labelsize=7)
    for ax in axes.ravel()[len(frames):]:
        ax.axis("off")
    fig.suptitle("Appendix: the 15 frames whose truth was changed (red star: old truth, green diamond: v2 truth, blue: handle)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def load_pred_points(preds: dict[str, Path], name: str) -> dict[str, np.ndarray | None]:
    return {m: (_record_point(d / f"{name}.json") if (d / f"{name}.json").exists() else None) for m, d in preds.items()}


__all__ = ["distribution", "example", "scores", "appendix_grid", "load_pred_points", "load", "mug_fit", "cKDTree"]
