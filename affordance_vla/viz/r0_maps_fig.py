"""R0 review panels A (input), B (the map, predicted over truth) and C (decoding) of one episode (matplotlib).

B follows the review standard: per view a predicted row and a true row; five columns: score heat (0-1), closing line,
approach arrow, contact depth (cm from the camera) and confidence. The truth is the module's painter (`paint_view`,
mode `ray`) given the oracle's contact, closing line and approach: S1-1's label definition for ONE target; the
scene's other graspable things (S1-1's template instances, ignored cells) are not painted, because an episode start
has no demonstration and the oracle names one contact only.
"""

from __future__ import annotations

import numpy as np
from matplotlib.ticker import FormatStrFormatter

from affordance_vla.affordance.labels import Target, paint_view
from affordance_vla.affordance.lift import project
from affordance_vla.viz.draw import cell_geometry, draw_arrows, draw_candidate, draw_lines, heat, show_image
from affordance_vla.viz.r0_data import Episode, hit_class
from affordance_vla.viz.r0_style import HIT_COLOR, INK, MODEL, MUTE, OTHER, TRUTH, VIEW_NAME, no_data

SIZE = 224
LINE_FLOOR = 0.3  # cells with a lower score do not draw a line or an arrow
COLUMNS = ("score", "closing line", "approach", "contact depth (cm)", "confidence")


def truth_maps(ep: Episode) -> list:
    """The painted truth map of both views (pixel resolution, patch 1)."""
    t = ep.truth
    target = Target(1, t["kind"], t["point"], t["closing"], t["approach"])
    return [
        paint_view(cam, np.asarray(d, np.float32), (d > 0).astype(np.int32), [target], True, "ray", True, False)
        for cam, d in zip(ep.cameras, ep.depth)
    ]


def panel_input(axes, ep: Episode) -> None:
    """A: the two camera images at 256 px and the instruction; the oracle's contact with its closing line and approach (green)."""
    t = ep.truth
    for v, ax in enumerate(axes):
        show_image(ax, ep.rgb[v])
        draw_candidate(ax, ep.cameras[v], t["point"], t["closing"], t["approach"], TRUTH, "true", marker_size=40)
        ax.set_title(f"A · {VIEW_NAME[v]}", loc="left", fontsize=8.5)
    axes[0].set_xlabel(f"“{ep.lang}”", fontsize=7.5, loc="left", color=INK)


def _colorbar(fig, im, ax, label: str) -> None:
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.01, format=FormatStrFormatter("%.2g"))
    cb.ax.tick_params(labelsize=5.5, length=1.5)
    cb.set_label(label, fontsize=5.5, labelpad=1)


def _truth_glyphs(axes, vm, camera, t: dict) -> None:
    """The oracle's closing line and approach arrow at its contact (the painted field is one blob of a few pixels)."""
    p = np.asarray(t["point"], float)
    for ax, vec, arrow in ((axes[1], t["closing"], False), (axes[2], t["approach"], True)):
        a, b = (p, p + 0.07 * np.asarray(vec)) if arrow else (p - 0.035 * np.asarray(vec), p + 0.035 * np.asarray(vec))
        uv, z = project(camera, np.stack([a, b]))
        if not (np.isfinite(uv).all() and (z > 0).all()):
            continue
        if arrow:
            ax.annotate(
                "",
                xy=tuple(uv[1]),
                xytext=tuple(uv[0]),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": TRUTH,
                    "lw": 1.6,
                    "shrinkA": 0,
                    "shrinkB": 0,
                    "mutation_scale": 9,
                },
            )
        else:
            ax.plot(uv[:, 0], uv[:, 1], color=TRUTH, lw=2.4, solid_capstyle="round")
        ax.scatter(*uv[0], s=14, color=TRUTH, zorder=5)


def _row(fig, axes, rgb: np.ndarray, vm, camera, color: str, first: bool, truth: dict | None = None) -> None:
    """One row of B: the five columns of one `ViewMap` over the image."""
    for ax in axes:
        show_image(ax, rgb, dim=0.35)
    cdepth_cm = np.where(vm.score >= 0.1, 100 * vm.cdepth, np.nan) if vm.cdepth is not None else None
    stride = 1 if vm.patch > 1 else 14
    g = cell_geometry(vm, LINE_FLOOR, stride=stride, topk=60) if truth is None else {"rows": []}
    sc = heat(axes[0], vm.score, SIZE, "magma", 0, 1, 0.8, mask=vm.score > 0.02)
    _colorbar(fig, sc, axes[0], "")
    if len(g["rows"]):
        draw_lines(axes[1], vm, g, color)
        draw_arrows(axes[2], vm, g, color)
    if truth is not None:
        _truth_glyphs(axes, vm, camera, truth)
    if cdepth_cm is not None and np.isfinite(cdepth_cm).any():
        lo, hi = np.nanmin(cdepth_cm) - 2, np.nanmax(cdepth_cm) + 2
        cd = heat(axes[3], np.nan_to_num(cdepth_cm, nan=lo), SIZE, "cividis", lo, hi, 0.85, mask=np.isfinite(cdepth_cm))
        _colorbar(fig, cd, axes[3], "")
    cf = heat(axes[4], vm.conf, SIZE, "viridis", 0, 1, 0.85, mask=vm.score >= 0.1)
    _colorbar(fig, cf, axes[4], "")
    if first:
        for ax, name in zip(axes, COLUMNS):
            ax.set_title(name, fontsize=7.5, color=INK)


def panel_map(fig, subgrid, ep: Episode) -> None:
    """B: two rows per view (predicted over true), five columns."""
    pred, truth = ep.view_maps, truth_maps(ep)
    rows = [(v, kind) for v in (0, 1) for kind in ("pred", "true")]
    for r, (v, kind) in enumerate(rows):
        axes = [fig.add_subplot(subgrid[r, c]) for c in range(5)]
        if kind == "pred" and pred is None:
            for ax in axes[:1]:
                no_data(ax, "the dense map of this episode start was not recomputed")
            for ax in axes[1:]:
                ax.axis("off")
            continue
        vm = pred[v] if kind == "pred" else truth[v]
        _row(
            fig,
            axes,
            ep.rgb[v],
            vm,
            ep.cameras[v],
            MODEL if kind == "pred" else TRUTH,
            r == 0,
            None if kind == "pred" else ep.truth,
        )
        axes[0].set_ylabel(
            f"{'predicted' if kind == 'pred' else 'truth'}\n{VIEW_NAME[v]}",
            fontsize=7,
            color=MODEL if kind == "pred" else TRUTH,
        )


def panel_decode(axes, ep: Episode) -> None:
    """C: the candidates after NMS (grey, with confidence / selection), the selected one (red star), the true contact (green
    star), the distance to it; the colour of the distance says hit (<= 3 cm), position off, wrong target."""
    err = ep.errors["contact_cm"]
    klass = hit_class(err)
    truth = ep.truth["point"]
    for v, ax in enumerate(axes):
        show_image(ax, ep.rgb[v], dim=0.25)
        for k, c in enumerate(ep.candidates):
            uv, z = project(ep.cameras[v], np.asarray(c["point_s21"], float))
            if not (np.isfinite(uv).all() and z[0] > 0):
                continue
            chosen = k == ep.chosen
            ax.scatter(
                *uv[0],
                s=95 if chosen else 28,
                marker="*" if chosen else "o",
                c=MODEL if chosen else OTHER,
                edgecolors="white",
                linewidths=0.8,
                zorder=6 if chosen else 4,
            )
            ax.text(
                uv[0, 0] + 4,
                uv[0, 1] - 4,
                f"c{k} {c['confidence']:.2f}",
                fontsize=5.8,
                color=MODEL if chosen else INK,
                bbox={"fc": "white", "ec": "none", "alpha": 0.6, "pad": 0.4},
                zorder=7,
            )
        uv, z = project(ep.cameras[v], truth)
        if np.isfinite(uv).all() and z[0] > 0:
            ax.scatter(*uv[0], s=95, marker="*", c=TRUTH, edgecolors="white", linewidths=0.8, zorder=8)
        ax.set_title(f"C · {VIEW_NAME[v]}", loc="left", fontsize=8.5)
    msg = "nothing decoded" if err is None else f"selected c{ep.chosen}: {err:.1f} cm from the true contact  →  {klass}"
    axes[0].set_xlabel(msg, fontsize=7.5, loc="left", color=HIT_COLOR[klass], fontweight="bold")
    n_ok = ep.correct_in_candidates
    axes[1].set_xlabel(
        f"{len(ep.candidates)} candidates after NMS; the right place {'IS' if n_ok else 'is NOT'} among them",
        fontsize=7,
        loc="left",
        color=MUTE,
    )
