"""Offline review pages of the S5 benchmark (AFFO-71, S5-2; review standard v1, offline panels A-E).

One episode page per frame: A inputs (two views, depth) -> B registration (fitted body, the three category axes, the
S4-1 category map pasted on the observed points) -> C decode (what the map reads on the observed points) -> D 3D view
(observed cloud, fitted body and handle, true and predicted contact) -> E record table (cells the simulator fills on
yellow). Colours: truth green, model red, plan blue, candidates grey. 3D in the robot base frame, cm and degrees;
annotations in English. A panel without data says why.

`episode_context` re-runs the registration of the main tier on the frame's inputs (the same functions the prediction
used) so the page shows its intermediate results; it never reads the prediction's `info` for geometry.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec

from affordance_vla.affordance import category_register as cr
from affordance_vla.affordance import category_register_pred as crp
from affordance_vla.affordance.category_map import carry, window_by_robot
from affordance_vla.affordance.lift import project
from affordance_vla.affordance.record import Record
from affordance_vla.affordance.schema import Camera
from affordance_vla.sim.object_surface import Surface
from affordance_vla.viz import category_pages as cp
from affordance_vla.viz.style import INK, MUTE, TRUTH, save, setup

MODEL, GREY, FILLED = cp.MODEL, cp.GREY, cp.FILLED
ORACLE, HEAD = "#8c1d10", "#a05a50"  # darker / hollow reds: other tiers' contacts (model colour family)
CLASS_COLOR = {"hit": TRUTH, "offset": "#e0a82e", "wrong": MODEL}
SIM_FILLED = ("width", "hold_width", "target_pose", "contact_patch", "motion", "feasibility")


@dataclass
class Context:
    """Everything one page needs of one frame."""

    name: str
    frame: dict  # s5_bench.load_frame
    truth: dict  # truth/<name>.json
    preds: dict  # tier -> prediction file dict
    rows: dict  # tier -> scored row
    model: object  # CategoryModel
    cams: list = field(default_factory=list)
    points: np.ndarray | None = None
    cands: list = field(default_factory=list)
    z_table: float | None = None
    chosen: object = None
    reg_frame: object = None
    carried: np.ndarray | None = None  # score per point of the chosen cluster (after the window)
    in_cat: np.ndarray | None = None
    handle_mask: np.ndarray | None = None
    oracle_points: np.ndarray | None = None
    oracle_cand: object = None
    notes: list = field(default_factory=list)


def _carried(model, points: np.ndarray, frame) -> tuple[np.ndarray, np.ndarray]:
    """The category map pasted on observed points and windowed, as `category_register_pred.read_label` does it."""
    if model._tree is None:
        from scipy.spatial import cKDTree

        model._tree = cKDTree(model.field.points)
    car = carry(model.field, frame, Surface(points, np.zeros_like(points)), tree=model._tree)
    car = window_by_robot(car, frame, np.zeros(3), True)
    return np.asarray(car.score, float), frame.point_to_category(points)


def episode_context(name, frame, truth, preds, rows, model, settings) -> Context:
    rc, cc, cal, rd = settings
    ctx = Context(name, frame, truth, preds, rows, model)
    ctx.cams = [Camera(f"v{v}", frame["K"][v], frame["T"][v], frame["depth"][v].shape) for v in range(2)]
    ctx.points = cr.lift_views(frame, rc)
    ctx.cands, ctx.z_table = crp.candidates(ctx.points, rc, cc)
    mine = cr.lift_views(frame, rc, [frame["target_mask"][v] for v in range(2)])
    if ctx.z_table is not None:
        mine = cr.above_table(mine, ctx.z_table, rc)
        ctx.oracle_cand = crp.single_candidate(mine, ctx.z_table, rc) if len(mine) else None
    ctx.oracle_points = mine
    if not ctx.cands:
        ctx.notes.append("no cluster above the counter fits a mug body: nothing to register")
        return ctx
    ctx.chosen = ctx.cands[0]
    if ctx.chosen.handle is None:
        ctx.notes.append("the handle is not visible in the chosen cluster: nothing is guessed")
        return ctx
    ctx.reg_frame = crp.register_frame(ctx.chosen.fit, ctx.chosen.handle[0], cal)
    ctx.carried, ctx.in_cat = _carried(model, ctx.chosen.points, ctx.reg_frame)
    ctx.handle_mask = (ctx.in_cat[:, 0] > rd.handle_x_min) & (np.abs(ctx.in_cat[:, 1]) < rd.handle_y_abs)
    return ctx


def grasp_of(pred: dict | None):
    rec = None if pred is None else pred.get("record")
    return None if rec is None else Record.from_dict(rec).grasp(rec["selected"])


def truth_grasp(truth: dict):
    rec = truth["truth_record"]
    return Record.from_dict(rec).grasp(rec["selected"])


# ---------------------------------------------------------------- panels


def _img(ax, ctx: Context, v: int, title: str) -> None:
    ax.imshow(ctx.frame["rgb"][v])
    ax.set_title(title, fontsize=8.5, loc="left")
    ax.set_xticks([])
    ax.set_yticks([])


def _mark(ax, cam, p, color, marker="o", size=60, hollow=False, label=None) -> None:
    uv, z = project(cam, np.asarray(p, float)[None])
    if np.isfinite(uv).all() and z[0] > 0:
        ax.scatter(
            uv[:, 0],
            uv[:, 1],
            s=size,
            marker=marker,
            facecolors="none" if hollow else color,
            edgecolors=color,
            linewidths=1.6,
            label=label,
            zorder=5,
        )


def _zoom(ax, ctx: Context, v: int, half: float = 38.0) -> None:
    uv, _ = project(ctx.cams[v], np.asarray(truth_grasp(ctx.truth).point)[None])
    if np.isfinite(uv).all():
        ax.set_xlim(uv[0, 0] - half, uv[0, 0] + half)
        ax.set_ylim(uv[0, 1] + half, uv[0, 1] - half)


def _contours(ax, mask: np.ndarray, color: str) -> None:
    if mask.any():
        ax.contour(mask.astype(float), levels=[0.5], colors=[color], linewidths=0.9)


def panel_a(fig, gs, ctx: Context) -> None:
    tg = truth_grasp(ctx.truth).point
    for v in range(2):
        ax = fig.add_subplot(gs[v])
        _img(ax, ctx, v, f"A  view {v}: RGB, target outline (green)")
        _contours(ax, ctx.frame["target_mask"][v], TRUTH)
        _mark(ax, ctx.cams[v], tg, TRUTH, size=55)
    for v in range(2):
        ax = fig.add_subplot(gs[2 + v])
        d = np.ma.masked_equal(ctx.frame["depth"][v], 0.0)
        ax.imshow(d, cmap="viridis", vmin=0.3, vmax=1.6)
        ax.set_title(f"A  view {v}: depth (m; black = none)", fontsize=8.5, loc="left")
        ax.set_xticks([])
        ax.set_yticks([])


def _circle_pts(c, r, z, n=60):
    t = np.linspace(0, 2 * np.pi, n)
    return np.stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t), np.full(n, z)], axis=1)


def _axes_pts(ctx: Context) -> dict:
    """The three category axes in the base frame, from the fitted origin: x towards the handle, y, z up."""
    f, fit = ctx.reg_frame, ctx.chosen.fit
    length = {"x": 1.7 * fit.radius, "y": 1.7 * fit.radius, "z": 1.15 * fit.height}
    return {k: (f.origin, f.origin + f.rotation[i] * length[k]) for i, k in enumerate("xyz")}


def _draw_axes_img(ax, cam, ctx: Context) -> None:
    for k, (a, b) in _axes_pts(ctx).items():
        uv, _ = project(cam, np.stack([a, b]))
        if np.isfinite(uv).all():
            ax.plot(uv[:, 0], uv[:, 1], color=MODEL if k == "x" else "#2b2f3a", lw=2.0 if k == "x" else 1.4, zorder=6)
            ax.text(uv[1, 0], uv[1, 1], k, color=MODEL if k == "x" else "#2b2f3a", fontsize=8, fontweight="bold")


def _body_wire(fit) -> list[np.ndarray]:
    return [_circle_pts(fit.centre, fit.radius, fit.z_bottom), _circle_pts(fit.centre, fit.radius, fit.z_top)]


def panel_b(fig, gs, ctx: Context) -> None:
    ok = ctx.reg_frame is not None
    for v in range(2):
        ax = fig.add_subplot(gs[v])
        _img(ax, ctx, v, f"B  view {v} (zoom): fit, axes x y z, map")
        _zoom(ax, ctx, v)
        if not ok:
            ax.text(
                0.5,
                0.5,
                "no data:\n" + ("handle not visible" if ctx.chosen is not None else "no cluster fits"),
                transform=ax.transAxes,
                ha="center",
                va="center",
                fontsize=8,
                color=MODEL,
                bbox=dict(fc="white", ec=MODEL, alpha=0.9),
            )
            continue
        for c in ctx.cands[1:]:
            uv, z = project(ctx.cams[v], c.points[::8])
            ax.scatter(uv[:, 0], uv[:, 1], s=1.2, color=GREY, alpha=0.5, linewidths=0)
        uv, _ = project(ctx.cams[v], ctx.chosen.points)
        ax.scatter(
            uv[:, 0],
            uv[:, 1],
            s=2.0,
            c=ctx.carried,
            cmap="Reds",
            vmin=0,
            vmax=max(ctx.carried.max(), 1e-6),
            linewidths=0,
        )
        for w in _body_wire(ctx.chosen.fit):
            uvw, _ = project(ctx.cams[v], w)
            ax.plot(uvw[:, 0], uvw[:, 1], color=MODEL, lw=1.0, alpha=0.9)
        _draw_axes_img(ax, ctx.cams[v], ctx)
    ax = fig.add_subplot(gs[2])
    top_down(ax, ctx, "B  top-down: fit and handle ray")
    ax = fig.add_subplot(gs[3])
    ax.set_title("B  category frame (x-y): observed on source", fontsize=8.5, loc="left")
    ax.tick_params(labelsize=6)
    if ok:
        pts = ctx.model.field.points
        ax.scatter(pts[::6, 0], pts[::6, 1], s=1.0, c=GREY, alpha=0.25, linewidths=0)
        ic, s_ = ctx.in_cat, ctx.carried
        ax.scatter(ic[s_ <= 0, 0], ic[s_ <= 0, 1], s=3, c="#3c6fd1", alpha=0.4, linewidths=0)
        ax.scatter(ic[s_ > 0, 0], ic[s_ > 0, 1], s=7, c=s_[s_ > 0], cmap="Reds", vmin=0, vmax=s_.max())
        ax.set_aspect("equal")
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "no data: nothing registered", transform=ax.transAxes, ha="center", color=MODEL)


def top_down(ax, ctx: Context, title: str) -> None:
    ax.set_title(title, fontsize=8.5, loc="left")
    ax.set_aspect("equal")
    ax.tick_params(labelsize=6)
    tg, tf = truth_grasp(ctx.truth), ctx.truth
    centre = np.asarray(tf["truth_record"]["meta"].get("centre_base_m", tg.point), float)[:2]
    ax.set_xlim(centre[0] - 0.16, centre[0] + 0.16)
    ax.set_ylim(centre[1] - 0.16, centre[1] + 0.16)
    near = ctx.points[
        (np.abs(ctx.points[:, :2] - centre).max(1) < 0.2) & (ctx.points[:, 2] > (ctx.z_table or 0.9) + 0.01)
    ]
    ax.scatter(near[::3, 0], near[::3, 1], s=1.0, color=GREY, alpha=0.4, linewidths=0)
    ax.scatter(*tg.point[:2], color=TRUTH, s=60, edgecolors="white", zorder=7, label="true contact")
    if ctx.chosen is not None:
        pts = ctx.chosen.points
        c = ctx.carried if ctx.carried is not None else "#3c6fd1"
        ax.scatter(pts[:, 0], pts[:, 1], s=2.0, c=c, cmap="Reds", linewidths=0, zorder=3)
        fit = ctx.chosen.fit
        w = _circle_pts(fit.centre, fit.radius, 0.0)
        ax.plot(w[:, 0], w[:, 1], color=MODEL, lw=1.1)
        if ctx.chosen.handle is not None:
            a = ctx.chosen.handle[0]
            ax.plot(
                *zip(fit.centre, fit.centre + 1.9 * fit.radius * np.array([np.cos(a), np.sin(a)])), color=MODEL, lw=2.0
            )
    ax.set_xlabel("x (m, forward)", fontsize=6)
    ax.set_ylabel("y (m)", fontsize=6)


def panel_c(fig, gs, ctx: Context, tier: str = "b_geo") -> None:
    ok = ctx.reg_frame is not None
    titles = ("C  carried score, x-z (category)", "C  carried score, x-y (category)")
    for k, ttl in enumerate(titles):
        ax = fig.add_subplot(gs[k])
        ax.set_title(ttl, fontsize=8.5, loc="left")
        ax.tick_params(labelsize=6)
        if not ok:
            ax.text(0.5, 0.5, "no data: nothing registered", transform=ax.transAxes, ha="center", color=MODEL)
            continue
        ic, s = ctx.in_cat, ctx.carried
        if k == 0:
            ax.scatter(ic[:, 0], ic[:, 2], s=3, c=s, cmap="Reds", vmin=0, vmax=max(s.max(), 1e-6))
            ax.axvline(1.05, color=MUTE, ls=":", lw=0.8)
            ax.set_xlabel("x (toward the handle)", fontsize=6)
            ax.set_ylabel("z", fontsize=6)
        else:
            m = ctx.handle_mask
            ax.scatter(ic[~m, 0], ic[~m, 1], s=2, color=GREY, alpha=0.4)
            ax.scatter(ic[m, 0], ic[m, 1], s=6, c=s[m], cmap="Reds", vmin=0, vmax=max(s.max(), 1e-6))
            ax.set_xlabel("x", fontsize=6)
            ax.set_ylabel("y", fontsize=6)
        _decoded_mark(ax, ctx, tier, k)
    ax = fig.add_subplot(gs[2:])
    ax.axis("off")
    lines = ["C  decode (what is read from the observed points)"]
    p = ctx.preds.get(tier, {})
    meta = (p.get("record") or {}).get("meta", {})
    lines += [
        f"status: {p.get('status')}",
        f"handle-region points scored: {meta.get('region_points', 'n/a')}",
        f"peak score: {meta.get('peak_score', 'n/a')}",
        f"peak region radius (m): {meta.get('region_radius_m', 'n/a')}",
    ]
    if ctx.chosen is not None and ctx.chosen.handle is not None:
        lines.append(f"handle points {ctx.chosen.handle[1]}, azimuth {np.degrees(ctx.chosen.handle[0]):.0f} deg")
    lines += ctx.notes
    ax.text(0.0, 1.0, "\n".join(lines), va="top", fontsize=8.5, family="monospace", color=INK)


def _decoded_mark(ax, ctx: Context, tier: str, k: int) -> None:
    g, tg = grasp_of(ctx.preds.get(tier)), truth_grasp(ctx.truth)
    for gr, col, lab in ((tg, TRUTH, "true"), (g, MODEL, "decoded")):
        if gr is None or ctx.reg_frame is None:
            continue
        c = ctx.reg_frame.point_to_category(np.asarray(gr.point)[None])[0]
        xy = (c[0], c[2]) if k == 0 else (c[0], c[1])
        ax.scatter(*xy, s=60, color=col, edgecolors="white", zorder=8, label=lab)
    ax.legend(fontsize=6, loc="best")


def panel_d(fig, gs, ctx: Context, tier: str = "b_geo") -> None:
    tg = truth_grasp(ctx.truth)
    centre = np.asarray(tg.point, float)
    for k, (name, view) in enumerate(cp.VIEWS.items()):
        ax = fig.add_subplot(gs[k], projection="3d")
        ax.view_init(*view)
        near = ctx.points[
            (np.abs(ctx.points - centre).max(1) < 0.16) & (ctx.points[:, 2] > (ctx.z_table or 0.9) + 0.005)
        ]
        ax.scatter(*near[::4].T, s=1.0, c=GREY, alpha=0.35, linewidths=0, depthshade=False)
        if ctx.chosen is not None:
            c = ctx.carried if ctx.carried is not None else "#3c6fd1"
            ax.scatter(*ctx.chosen.points.T, s=1.8, c=c, cmap="Reds", linewidths=0, depthshade=False)
            for w in _body_wire(ctx.chosen.fit):
                ax.plot(*w.T, color=MODEL, lw=0.8)
            if ctx.chosen.handle is not None:
                a, fit = ctx.chosen.handle[0], ctx.chosen.fit
                p0 = np.array([*fit.centre, fit.z_bottom + 0.5 * fit.height])
                ax.plot(*zip(p0, p0 + 1.8 * fit.radius * np.array([np.cos(a), np.sin(a), 0])), color=MODEL, lw=1.8)
        cp.arrows3d(ax, tg.point, np.asarray(tg.closing), np.asarray(tg.approach), None, TRUTH, label="truth")
        g = grasp_of(ctx.preds.get(tier))
        if g is not None:
            cp.arrows3d(ax, g.point, np.asarray(g.closing), np.asarray(g.approach), None, MODEL, label=f"{tier} (red)")
        for t2, mk, col in (("b_oracle", "D", ORACLE), ("s32", "s", HEAD)):
            g2 = grasp_of(ctx.preds.get(t2))
            if g2 is not None and t2 != tier:
                ax.scatter(
                    *g2.point,
                    s=45,
                    marker=mk,
                    facecolors="none",
                    edgecolors=col,
                    linewidths=1.5,
                    depthshade=False,
                    label=t2,
                )
        cp._limits(ax, centre, 0.09)
        ax.set_title(f"D  3D, {name} (base frame; arrows 5 cm)", fontsize=8.5, loc="left")
        if k == 0:
            ax.legend(fontsize=6, loc="upper left")


def _fmt(v, nd=3):
    if v is None:
        return "-"
    return ", ".join(f"{x:.{nd}f}" for x in np.ravel(v)) if not isinstance(v, str) else v


def panel_e(fig, gs, ctx: Context) -> None:
    ax = fig.add_subplot(gs)
    ax.axis("off")
    ax.set_title(
        "E  record and plan (yellow = filled by the simulator / the category, not read from the image)",
        fontsize=8.5,
        loc="left",
    )
    tiers = [t for t in ("b_geo", "b_oracle", "s32") if t in ctx.preds]
    tg = truth_grasp(ctx.truth)
    cols = ["field"] + [f"{t}" for t in tiers] + ["truth"]
    rows = []
    for f_, unit_ in (("point", "m"), ("approach", ""), ("closing", "")):
        r = [f"{f_} {unit_}".strip()]
        for t in tiers:
            g = grasp_of(ctx.preds[t])
            r.append("-" if g is None else _fmt(getattr(g, f_), 3))
        rows.append(r + [_fmt(getattr(tg, f_), 3)])
    for f_ in SIM_FILLED:
        r = [f_]
        for t in tiers:
            g = grasp_of(ctx.preds[t])
            r.append(
                "-" if g is None else _fmt(getattr(g, f_, None) if f_ in ("width", "hold_width") else "category/sim")
            )
        rows.append(r + [_fmt(getattr(tg, f_, None)) if f_ in ("width", "hold_width") else "sim"])
    for lab, key, nd in (
        ("status", "status", 0),
        ("contact error (cm)", "error_cm", 1),
        ("closing (deg)", "closing_deg", 0),
        ("approach (deg)", "approach_deg", 0),
        ("class", "cls", 0),
    ):
        r = [lab]
        for t in tiers:
            v = ctx.rows.get(t, {}).get(key)
            r.append("-" if v is None or v != v else (v if isinstance(v, str) else f"{v:.{nd}f}"))
        rows.append(r + [""])
    tab = ax.table(
        cellText=rows, colLabels=cols, loc="upper left", cellLoc="left", colWidths=[0.18] + [0.22] * len(tiers) + [0.22]
    )
    tab.auto_set_font_size(False)
    tab.set_fontsize(7.2)
    tab.scale(1, 1.15)
    for (i, j), cell in tab.get_celld().items():
        if i > 0 and rows[i - 1][0] in SIM_FILLED:
            cell.set_facecolor(FILLED)
        if i > 0 and rows[i - 1][0] == "class" and 0 < j <= len(tiers):
            cell.set_text_props(color=CLASS_COLOR.get(rows[i - 1][j], INK), fontweight="bold")


def episode_page(path, ctx: Context, head: list[str], tier: str = "b_geo"):
    """One page A-E of one frame; `head`: header lines (first one bold)."""
    setup()
    fig = plt.figure(figsize=(17, 21))
    gs = GridSpec(5, 1, figure=fig, height_ratios=[1.0, 1.15, 1.0, 1.35, 1.25], hspace=0.28, top=0.93, bottom=0.02)
    rows = [GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[i], wspace=0.12) for i in range(4)]
    panel_a(fig, rows[0], ctx)
    panel_b(fig, rows[1], ctx)
    panel_c(fig, rows[2], ctx, tier)
    panel_d(fig, GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[3], wspace=0.05), ctx, tier)
    panel_e(fig, gs[4], ctx)
    cp.header(fig, head, bad=ctx.rows.get(tier, {}).get("cls") != "hit")
    return save(fig, path)
