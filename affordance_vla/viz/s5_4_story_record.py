"""S5-4 review story: figure 1 (the map) and figure 2 (decoding and record -> plan); see s5_4_story."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from affordance_vla.viz import r2_panels as P
from affordance_vla.viz import s5_4_reg_panels as reg
from affordance_vla.viz.r0_data import hit_class
from affordance_vla.viz.r0_maps_fig import panel_map as r0_map
from affordance_vla.viz.r0_style import GT_FILL, INK, MUTE, TRUTH, fmt_vec, setup
from affordance_vla.viz.s5_4_story_base import COLOURS, NAMES, W_IN, Story, _tag, _title


# ---- figure 1: the map --------------------------------------------------------------------------------------------------
def map_figure(story: Story):
    setup()
    fig = plt.figure(figsize=(W_IN, 17.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.8, 1.25], hspace=0.08, left=0.03, right=0.985, top=0.935, bottom=0.015)
    _title(fig, "Figure 1 · the map at the episode start", story.head())
    rg = gs[0].subgridspec(1, 3, wspace=0.1, width_ratios=[1, 1, 0.8])
    ep = story.eps.get("K-Pred-Reg")
    if ep is not None:
        _reg_row(fig, rg, ep)
    kp = story.eps.get("K-Pred")
    k = None if kp is None else kp.kpred_episode()
    if k is not None:
        r0_map(fig, gs[1].subgridspec(4, 5, hspace=0.18, wspace=0.12), k)
    return fig


def _reg_row(fig, grid, ep) -> None:
    r = reg.load(ep)
    if r is None or r.map is None:
        return
    m = r.map
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[0, 2])]
    half = 34
    for v in range(2):
        uv0, _ = reg.project(r.cameras[v], r.truth)
        u, w = (int(round(float(x))) for x in uv0[0])
        u0, v0 = (
            int(np.clip(u - half, 0, r.rgb[v].shape[1] - 2 * half)),
            int(np.clip(w - half, 0, r.rgb[v].shape[0] - 2 * half)),
        )
        axes[v].imshow(
            r.rgb[v][v0 : v0 + 2 * half, u0 : u0 + 2 * half],
            extent=(u0, u0 + 2 * half, v0 + 2 * half, v0),
            interpolation="nearest",
            alpha=0.55,
        )
        uv, depth = reg.project(r.cameras[v], m["points"])
        ok = np.isfinite(uv).all(axis=1) & (depth > 0)
        sc = axes[v].scatter(uv[ok, 0], uv[ok, 1], c=m["score"][ok], cmap="viridis", vmin=0, vmax=1, s=34, zorder=4)
        reg._star(axes[v], r.cameras[v], r.truth, TRUTH, 330)
        if r.selected is not None:
            reg._star(axes[v], r.cameras[v], r.selected, COLOURS["K-Pred-Reg"], 330, 9)
        (
            axes[v].set_xlim(u0, u0 + 2 * half),
            axes[v].set_ylim(v0 + 2 * half, v0),
            axes[v].set_xticks([]),
            axes[v].set_yticks([]),
        )
        axes[v].set_title(f"route B · carried score on the mug, {reg.VIEW_NAME[v]} (zoom)", loc="left", fontsize=11)
    cb = fig.colorbar(sc, ax=axes[:2], fraction=0.025, pad=0.01, location="bottom")
    cb.ax.tick_params(labelsize=8)
    top = axes[2]
    pts = m["points"]
    top.scatter(pts[:, 0], pts[:, 1], c=m["score"], cmap="viridis", vmin=0, vmax=1, s=22, zorder=3)
    angle = np.linspace(0, 2 * np.pi, 120)
    cx, cy = m["centre_xy"]
    top.plot(cx + m["radius"] * np.cos(angle), cy + m["radius"] * np.sin(angle), color=MUTE, lw=1.0, zorder=2)
    top.annotate(
        "",
        xy=(cx + 0.06 * np.cos(m["azimuth"]), cy + 0.06 * np.sin(m["azimuth"])),
        xytext=(cx, cy),
        arrowprops={"arrowstyle": "->", "color": "#555", "lw": 1.6},
        zorder=2,
    )
    top.scatter(*r.truth[:2], s=260, marker="*", c=TRUTH, edgecolors="white", linewidths=0.8, zorder=6)
    if r.selected is not None:
        top.scatter(
            *r.selected[:2], s=260, marker="*", c=COLOURS["K-Pred-Reg"], edgecolors="white", linewidths=0.8, zorder=7
        )
    top.set_aspect("equal")
    top.tick_params(labelsize=8)
    top.set_title("route B · top view (x, y), m", loc="left", fontsize=11)
    top.set_xlabel(
        f"grey circle: fitted body; grey arrow: handle azimuth; fit inliers {float(m['inlier_share']):.2f}",
        fontsize=8.5,
    )


# ---- figure 2: decoding and record -> plan ---------------------------------------------------------------------------------
def _star_view(ax, rgb, cam, items) -> None:
    reg.show_image(ax, rgb, dim=0.2)
    for point, colour, size, label in items:
        uv, depth = reg.project(cam, np.asarray(point, float))
        if np.isfinite(uv).all() and depth[0] > 0:
            ax.scatter(*uv[0], s=size, marker="*", c=colour, edgecolors="white", linewidths=0.9, zorder=8)
            if label:
                ax.text(
                    uv[0, 0] + 5,
                    uv[0, 1] - 5,
                    label,
                    fontsize=9,
                    color=colour,
                    fontweight="bold",
                    bbox={"fc": "white", "ec": "none", "alpha": 0.75, "pad": 0.5},
                    zorder=9,
                )


def _stars(r, k) -> list:
    items = [(r.truth, TRUTH, "true contact")]
    if k is not None and k.selected is not None:
        e = k.errors["contact_cm"]
        items.append((k.selected["point"], COLOURS["K-Pred"], f"K-Pred {e:.1f} cm"))
    if r.selected is not None:
        items.append((r.selected, COLOURS["K-Pred-Reg"], f"route B {r.error_cm:.1f} cm"))
    return items


def _zoom(ax, rgb, cam, centre, items, half: int = 26) -> None:
    uv, _ = reg.project(cam, np.asarray(centre, float))
    u, v = (int(round(float(x))) for x in uv[0])
    u0, v0 = int(np.clip(u - half, 0, rgb.shape[1] - 2 * half)), int(np.clip(v - half, 0, rgb.shape[0] - 2 * half))
    ax.imshow(
        rgb[v0 : v0 + 2 * half, u0 : u0 + 2 * half],
        extent=(u0, u0 + 2 * half, v0 + 2 * half, v0),
        interpolation="nearest",
    )
    for point, colour, label in items:
        p, depth = reg.project(cam, np.asarray(point, float))
        if np.isfinite(p).all() and depth[0] > 0:
            ax.scatter(*p[0], s=170, marker="*", c=colour, edgecolors="white", linewidths=0.9, zorder=8)
    ax.set_xlim(u0, u0 + 2 * half), ax.set_ylim(v0 + 2 * half, v0), ax.set_xticks([]), ax.set_yticks([])


def _given(ep) -> dict | None:
    q = P.first_plan(ep)
    if q is None:
        return None
    return {
        "plan": np.asarray(q["plan"], float),
        "truth": np.asarray(q.get("plan_true", q["plan"]), float),
        "contact": np.asarray(q["contact"], float),
    }


def record_figure(story: Story):
    setup()
    fig = plt.figure(figsize=(W_IN, 17.0))
    gs = fig.add_gridspec(
        3, 1, height_ratios=[1.15, 0.95, 1.0], hspace=0.12, left=0.04, right=0.985, top=0.935, bottom=0.02
    )
    _title(fig, "Figure 2 · decoding, record and plan", story.head())
    r = reg.load(story.eps["K-Pred-Reg"]) if "K-Pred-Reg" in story.eps else None
    k = story.eps["K-Pred"].kpred_episode() if "K-Pred" in story.eps else None
    cg = gs[0].subgridspec(2, 4, wspace=0.05, hspace=0.12, height_ratios=[1, 0.16])
    if r is not None:
        items = _stars(r, k)
        for v in range(2):
            ax = fig.add_subplot(cg[0, v])
            _star_view(ax, r.rgb[v], r.cameras[v], [(p, c, 260, lab) for p, c, lab in items])
            _tag(ax, f"C · decoded contact, {reg.VIEW_NAME[v]}")
            zx = fig.add_subplot(cg[0, 2 + v])
            _zoom(zx, r.rgb[v], r.cameras[v], r.truth, items)
            _tag(zx, f"C · zoom, {reg.VIEW_NAME[v]}")
        ax = fig.add_subplot(cg[1, :])
        ax.axis("off")
        lines = []
        if k is not None and k.errors["contact_cm"] is not None:
            e = k.errors["contact_cm"]
            lines.append(
                f"K-Pred (2D head): {e:.1f} cm from the true contact -> {hit_class(e)}  ({len(k.candidates)} candidates)"
            )
        lines.append(
            f"K-Pred-Reg (route B): {r.error_cm:.1f} cm -> {hit_class(r.error_cm)}  (one candidate: the handle-region peak)"
            if r.error_cm is not None
            else f"K-Pred-Reg (route B): nothing decoded ({r.status})"
        )
        ax.text(0, 0.5, "\n".join(lines), fontsize=10, va="center", color=INK, linespacing=1.5)
    given = {g: _given(story.eps[g]) for g in ("K-GT", "K-Pred", "K-Pred-Reg") if g in story.eps}
    truth_ep = next((story.eps[g] for g in ("K-Pred-Reg", "K-Pred", "K-GT") if g in story.eps), None)
    dg = gs[1].subgridspec(1, 2, wspace=0.15)
    if truth_ep is not None and given:
        _directions(fig, dg, truth_ep, given)
    _record_table(fig.add_subplot(gs[2]), story, given, truth_ep)
    return fig


def _directions(fig, grid, truth_ep, given: dict) -> None:
    true_c = P.true_in_obs_frame(truth_ep)
    first = next(iter(given.values()))
    series = [("truth", true_c, first["truth"])] + [
        (g, v["contact"], v["plan"]) for g, v in given.items() if g != "K-GT"
    ]
    for col, ((i, j), name) in enumerate(zip(((0, 1), (0, 2)), ("top view (x, y)", "front view (x, z)"))):
        ax = fig.add_subplot(grid[col])
        for g, contact, vec in series:
            if contact is None:
                continue
            colour = COLOURS[g]
            ax.plot(
                contact[i], contact[j], marker="o", color=colour, ms=8, label=NAMES.get(g, "truth (category label)")
            )
            for sl, style in ((slice(6, 9), "-"), (slice(9, 12), "--")):
                v = vec[sl]
                if np.linalg.norm(v):
                    d = P.ARROW_M * v / np.linalg.norm(v)
                    ax.annotate(
                        "",
                        xy=(contact[i] + d[i], contact[j] + d[j]),
                        xytext=(contact[i], contact[j]),
                        arrowprops={"arrowstyle": "->", "color": colour, "lw": 2.0, "ls": style},
                    )
        pts = np.array([c[[i, j]] for _, c, _ in series if c is not None])
        lo, hi = pts.min(axis=0) - 0.075, pts.max(axis=0) + 0.075
        span = max(hi - lo)
        mid = (lo + hi) / 2
        ax.set_xlim(mid[0] - span / 2, mid[0] + span / 2), ax.set_ylim(mid[1] - span / 2, mid[1] + span / 2)
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=9)
        ax.set_title(f"D · {name}, m; arrows 5 cm (solid approach, dashed closing line)", fontsize=10, loc="left")
        if col == 0:
            ax.legend(fontsize=9, frameon=False, loc="best")


def _record_table(ax, story: Story, given: dict, truth_ep) -> None:
    ax.axis("off")
    if truth_ep is None or not given:
        return
    true_c = P.true_in_obs_frame(truth_ep)
    first = next(iter(given.values()))
    cols = ("field", "truth (category label)", *(g for g in ("K-Pred", "K-Pred-Reg") if g in given), "source")
    err = {g: 100 * float(np.linalg.norm(v["contact"] - true_c)) for g, v in given.items() if true_c is not None}
    rows = [
        (
            "contact (m)",
            fmt_vec(true_c, 2),
            *(f"{fmt_vec(given[g]['contact'], 2)}  {err[g]:.1f} cm" for g in cols[2:-1]),
            "map decode",
        )
    ]
    for name, sl in P.FIELDS:
        t = first["truth"][sl]
        cells = []
        for g in cols[2:-1]:
            v = given[g]["plan"][sl]
            if name == "kind":
                cells.append(P.KINDS[int(np.argmax(v))])
            else:
                e = P.angle_deg(v, t, line=name == "closing")
                cells.append(f"{fmt_vec(v, 2)}  {'-' if e is None else f'{e:.0f} deg'}")
        tv = P.KINDS[int(np.argmax(t))] if name == "kind" else fmt_vec(t, 2)
        rows.append((name, tv, *cells, "simulator" if name in P.GT_FIELDS else "map decode"))
    widths = [0.10, 0.20, *([0.26] * (len(cols) - 3)), 0.12]
    ax.set_title(
        "E · record → plan the policy started with (error against the category truth; K-GT is given the truth itself)",
        fontsize=10.5,
        loc="left",
    )
    for r, row in enumerate((cols, *rows)):
        x = 0.0
        for w, cell in zip(widths, row):
            fill = r > 0 and row[0] in P.GT_FIELDS
            ax.text(
                x,
                0.95 - r * 0.13,
                cell,
                transform=ax.transAxes,
                fontsize=9.5,
                va="top",
                family="monospace",
                fontweight="bold" if r == 0 else "normal",
                bbox={"fc": GT_FILL, "ec": "none", "pad": 1.5} if fill else None,
            )
            x += w
    ax.text(
        0,
        0.0,
        "yellow = filled from the simulator (`plan.gt_fields`), not the map's work; the plan vector also holds the plan's reach, scaled by 0.10 m.",
        transform=ax.transAxes,
        fontsize=8.5,
        color=MUTE,
    )
