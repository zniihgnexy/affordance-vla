"""Panels A-E of the S5-3 review pages (visualisation standard v1, section 2) for the offline benchmark.

The offline benchmark has no policy, so F (actions), G (outcome keyframes) and the video do not exist; the page says so.
Colours follow standard section 1: truth green, what the model gives red, rejected candidates grey, fields filled
from the truth yellow (none in this route: nothing is filled). 3D is the robot base frame, distances in cm,
angles in degrees.
Labels inside figures are English, explanations Chinese.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

from affordance_vla.affordance.lift import project
from affordance_vla.affordance.record import line_angle_deg, unit
from affordance_vla.affordance.schema import SYM6, Camera
from affordance_vla.viz.draw import show_image
from affordance_vla.viz.style import INK, MUTE, TRUTH

PRED, GREY, YELLOW = "#d6432f", "#9a9a9a", "#fff3a8"
HIT_M, WRONG_M, SIGMA_M, ARROW_M, PEAK_MIN = 0.03, 0.10, 0.02, 0.05, 0.3
CLASS_COLOR = {"hit": "#1f9d6b", "offset": "#d9962b", "wrong": "#b3261e"}
CLASS_NOTE = {"hit": "hit (<= 3 cm)", "offset": "position off (3-10 cm)", "wrong": "wrong target (> 10 cm)"}
NO_F_G = "NO DATA: the offline benchmark has no policy: no actions (F), keyframes (G) or video (S5-4)"


@dataclass
class PageData:
    """Everything one page draws: the exported frame, the head's raw outputs, its record and a header."""

    name: str
    frame: dict
    out: dict  # xyz, pad, pix (v, u), view, score, dir, appr, sel (logits)
    record: dict | None
    header: dict = field(default_factory=dict)

    @property
    def cams(self) -> list[Camera]:
        h, w = self.frame["rgb"].shape[1:3]
        return [Camera(f"v{i}", self.frame["K"][i], self.frame["T"][i], (h, w)) for i in range(len(self.frame["rgb"]))]

    @property
    def truth(self) -> dict:
        g = json.loads(self.frame["truth_record"])["grasps"][0]
        return {"point": np.asarray(g["point"]), "closing": unit(g["closing"]), "approach": unit(g["approach"])}

    @property
    def pred(self) -> dict | None:
        """The selected grasp of the record (point, closing, approach, id) and the others."""
        if not self.record:
            return None
        sel = self.record["selected"]
        gs = [
            {
                "id": g["id"],
                "point": np.asarray(g["point"]),
                "closing": unit(g["closing"]),
                "approach": unit(g["approach"]),
                "peak": (self.record.get("decode_log") or [{}] * 99)[i].get("peak_score"),
                "sel": (self.record.get("decode_log") or [{}] * 99)[i].get("sel"),
            }
            for i, g in enumerate(self.record["grasps"])
        ]
        top = next(g for g in gs if g["id"] == sel)
        return {**top, "all": gs}

    def errors(self) -> dict | None:
        p, t = self.pred, self.truth
        if p is None:
            return None
        return {
            "contact_cm": 100 * float(np.linalg.norm(p["point"] - t["point"])),
            "closing_deg": float(line_angle_deg(p["closing"], t["closing"])),
            "approach_deg": float(np.degrees(np.arccos(np.clip(p["approach"] @ t["approach"], -1, 1)))),
        }

    def result_class(self) -> str:
        e = self.errors()
        if e is None or e["contact_cm"] / 100 > WRONG_M:
            return "wrong"
        return "hit" if e["contact_cm"] / 100 <= HIT_M else "offset"


def sig(x) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(x, np.float64)))


def top_lines(d6: np.ndarray) -> np.ndarray:
    """(N, 6) sym6 -> (N, 3) unit line: dominant eigenvector of each point's 3x3 matrix."""
    m = np.zeros((len(d6), 3, 3))
    for k, (i, j) in enumerate(SYM6):
        m[:, i, j] = m[:, j, i] = d6[:, k]
    return np.linalg.eigh(m)[1][:, :, -1]


def nodata(ax, text: str, size: float = 8.0) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.text(0.5, 0.5, text, ha="center", va="center", wrap=True, fontsize=size, color=MUTE, transform=ax.transAxes)


def _in_view(d: PageData, v: int) -> np.ndarray:
    return (d.out["view"] == v) & ~d.out["pad"]


def _seg(cam: Camera, p: np.ndarray, vec: np.ndarray, half: float) -> np.ndarray | None:
    """Pixel segment of the 3D segment p -/+ half * vec (None if behind the camera)."""
    pix, z = project(cam, np.stack([p - half * vec, p + half * vec]))
    return None if (z <= 0).any() or not np.isfinite(pix).all() else pix


# --- A ---------------------------------------------------------------------------------------------------------------
def panel_a(axs, d: PageData) -> None:
    for v, ax in enumerate(axs):
        show_image(ax, d.frame["rgb"][v])
        m = d.frame["target_mask"][v]
        if m.any():
            ax.contour(m.astype(float), levels=[0.5], colors=[TRUTH], linewidths=0.8)
        ax.set_title(f"view {v}: RGB + target outline (truth, green)", fontsize=8)


# --- B ---------------------------------------------------------------------------------------------------------------
COLS = ("score", "closing line", "approach", "contact depth (cm)", "confidence")


def _heat(ax, d: PageData, v: int, vals, cmap: str, vmin=0.0, vmax=1.0):
    show_image(ax, d.frame["rgb"][v], dim=0.6)
    s = _in_view(d, v)
    pix = d.out["pix"][s]
    return ax.scatter(pix[:, 1], pix[:, 0], c=vals[s], s=4.5, marker="s", linewidths=0, cmap=cmap, vmin=vmin, vmax=vmax)


def _dir_marks(ax, d: PageData, v: int, idx: np.ndarray, vec: np.ndarray, color: str, arrows: bool) -> None:
    cam, xyz = d.cams[v], d.out["xyz"]
    segs, tails, heads = [], [], []
    for i in idx:
        if arrows:
            pix = _seg(cam, xyz[i], vec[i], ARROW_M / 2)
            if pix is not None:
                tails.append(pix[0])
                heads.append(pix[1] - pix[0])
        else:
            pix = _seg(cam, xyz[i], vec[i], 0.012)
            if pix is not None:
                segs.append(pix)
    if segs:
        ax.add_collection(LineCollection(segs, colors=color, linewidths=1.1))
    if tails:
        t, h = np.asarray(tails), np.asarray(heads)
        ax.quiver(t[:, 0], t[:, 1], h[:, 0], h[:, 1], color=color, angles="xy", scale_units="xy", scale=1, width=0.006)


def _pick(score: np.ndarray, sel: np.ndarray, k: int = 28) -> np.ndarray:
    """The strongest points of a view (score >= half of the peak and >= the decoder's minimum peak), thinned to at
    most k: a view whose peak is below the decoder's threshold shows no marks."""
    if not sel.any():
        return np.array([], int)
    ids = np.flatnonzero(sel & (score >= max(0.5 * score[sel].max(), PEAK_MIN)))
    return ids[:: max(1, len(ids) // k)]


def panel_b(axs, d: PageData) -> None:
    """axs: (4, 5) axes = (view 0 pred, view 0 truth, view 1 pred, view 1 truth) x the five layers."""
    t = d.truth
    score = sig(d.out["score"])
    dist = np.linalg.norm(d.out["xyz"] - t["point"], axis=1)
    tscore = np.exp(-0.5 * (dist / SIGMA_M) ** 2)
    pd_, ad = top_lines(d.out["dir"].astype(np.float64)), d.out["appr"].astype(np.float64)
    tmask = np.array([d.frame["target_mask"][v, r, c] for v, (r, c) in zip(d.out["view"], d.out["pix"])], float)
    for v in range(2):
        pr, tr = axs[2 * v], axs[2 * v + 1]
        s = _in_view(d, v)
        for row, label in ((pr, "pred"), (tr, "truth")):
            row[0].set_ylabel(f"view {v} {label}", fontsize=8, color=PRED if label == "pred" else TRUTH)
        _heat(pr[0], d, v, score, "viridis")
        _heat(tr[0], d, v, tscore, "viridis")
        for ax, vals_ids, vec, col, arrows in (
            (pr[1], _pick(score, s), pd_, PRED, False),
            (tr[1], _pick(tscore, s), np.tile(t["closing"], (len(dist), 1)), TRUTH, False),
            (pr[2], _pick(score, s), ad, PRED, True),
            (tr[2], _pick(tscore, s), np.tile(t["approach"], (len(dist), 1)), TRUTH, True),
        ):
            show_image(ax, d.frame["rgb"][v], dim=0.45)
            _dir_marks(ax, d, v, vals_ids, vec, col, arrows)
        for ax in (pr[3], tr[3]):
            nodata(ax, "NO DATA: this head does not predict\ncontact depth (points carry 3D)", 7)
        c = _heat(pr[4], d, v, sig(d.out["sel"]), "magma")
        _heat(tr[4], d, v, tmask, "magma")
        if v == 0:
            for ax, name in zip(axs[0], COLS):
                ax.set_title(name, fontsize=8)
        if v == 1:
            axs[2][4].figure.colorbar(c, ax=[axs[2][4], axs[3][4]], fraction=0.05, pad=0.02, label="0-1")


# --- C ---------------------------------------------------------------------------------------------------------------
def panel_c(axs, d: PageData) -> None:
    p, t = d.pred, d.truth
    e = d.errors()
    cls = d.result_class()
    for v, ax in enumerate(axs):
        show_image(ax, d.frame["rgb"][v], dim=0.35)
        cam = d.cams[v]
        tp, _ = project(cam, t["point"])
        ax.plot(*tp[0], "*", ms=15, color=TRUTH, mec="white", mew=0.8, zorder=5)
        if p is None:
            ax.text(5, 12, "no record: nothing decoded (peak < 0.3)", color=PRED, fontsize=8)
            continue
        for g in p["all"]:
            gp, z = project(cam, g["point"])
            h, w = d.frame["rgb"].shape[1:3]
            if z[0] <= 0 or not np.isfinite(gp).all() or not (0 <= gp[0, 0] < w and 0 <= gp[0, 1] < h):
                continue
            if g["id"] == p["id"]:
                ax.plot(*gp[0], "*", ms=15, color=PRED, mec="white", mew=0.8, zorder=6)
            else:
                ax.plot(*gp[0], "o", ms=6, color=GREY, mec="white", mew=0.6, zorder=4)
            tag = f"{g['peak']:.2f}" if g["peak"] is not None else ""
            ax.text(gp[0, 0] + 4, gp[0, 1] - 3, tag, fontsize=6.5, color=PRED if g["id"] == p["id"] else INK)
        ax.set_title(f"view {v}: candidates (grey), selected (red *), truth (green *)", fontsize=7.5)
    axs[0].text(
        4,
        214,
        f"{e['contact_cm']:.1f} cm  {CLASS_NOTE[cls]}" if e else "no record: counted as wrong target",
        color="white",
        fontsize=9,
        fontweight="bold",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.25", "fc": CLASS_COLOR[cls], "ec": "none"},
    )


# --- D ---------------------------------------------------------------------------------------------------------------
def _cloud(d: PageData) -> tuple[np.ndarray, np.ndarray]:
    s = ~d.out["pad"]
    v, pix = d.out["view"][s].astype(int), d.out["pix"][s].astype(int)
    rgb = np.array([d.frame["rgb"][a, r, c] for a, (r, c) in zip(v, pix)]) / 255.0
    return d.out["xyz"][s], rgb


def _draw_grasp(ax, axes: tuple[int, int], g: dict, color: str) -> None:
    i, j = axes
    p = g["point"]
    ax.plot(p[i], p[j], "*", ms=12, color=color, mec="white", mew=0.6, zorder=6)
    a, b = p - ARROW_M / 2 * g["closing"], p + ARROW_M / 2 * g["closing"]
    ax.plot([a[i], b[i]], [a[j], b[j]], "-", color=color, lw=2.2, zorder=5)
    tail = p - ARROW_M * g["approach"]  # approach: palm to fingertips, tip at the contact, 5 cm
    arrow = {"arrowstyle": "-|>", "color": color, "lw": 1.6}
    ax.annotate("", xy=(p[i], p[j]), xytext=(tail[i], tail[j]), arrowprops=arrow)


def panel_d(axs, d: PageData) -> None:
    xyz, rgb = _cloud(d)
    t, p = d.truth, d.pred
    near = np.linalg.norm(xyz - t["point"], axis=1) < 0.35
    for ax, (i, j), (xl, yl), title in (
        (axs[0], (1, 2), ("y (m)", "z (m)"), "front: y-z, base frame"),
        (axs[1], (0, 1), ("x (m)", "y (m)"), "top: x-y, base frame"),
    ):
        order = np.argsort(xyz[near][:, 0] if j == 2 else xyz[near][:, 2])
        ax.scatter(xyz[near][order, i], xyz[near][order, j], c=rgb[near][order], s=2.0, linewidths=0, alpha=0.9)
        _draw_grasp(ax, (i, j), t, TRUTH)
        if p is not None:
            _draw_grasp(ax, (i, j), p, PRED)
        ax.set_aspect("equal")
        ax.set_xlabel(xl, fontsize=7)
        ax.set_ylabel(yl, fontsize=7)
        ax.tick_params(labelsize=6)
        ax.set_title(title, fontsize=8)
    e = d.errors()
    txt = (
        "no record"
        if e is None
        else f"contact {e['contact_cm']:.1f} cm   closing {e['closing_deg']:.0f} deg"
        f"   approach {e['approach_deg']:.0f} deg   motion: not predicted (a grasp has none)"
    )
    axs[1].text(1.0, -0.2, txt, transform=axs[1].transAxes, ha="right", fontsize=7, color=INK)
    axs[0].legend(
        handles=[Line2D([], [], color=TRUTH, lw=2, label="truth"), Line2D([], [], color=PRED, lw=2, label="pred")],
        fontsize=7,
        loc="upper right",
        frameon=False,
    )


# --- E ---------------------------------------------------------------------------------------------------------------
def _v3(x) -> str:
    return "(" + ", ".join(f"{v:+.3f}" for v in x) + ")"


def table_rows(d: PageData) -> list[list[str]]:
    """Field, pred, truth, error, unit, frame, source. Nothing is filled from the truth in this route."""
    p, t, e = d.pred, d.truth, d.errors()
    src = "map decode" if p else "-"
    if p is None:
        return [["selected grasp", "none", "g0", "-", "-", "base", "-"]]
    return [
        ["selected grasp", p["id"], "g0", "-", "-", "base", src],
        ["point", _v3(p["point"]), _v3(t["point"]), f"{e['contact_cm']:.1f}", "m / cm", "base", src],
        ["closing line", _v3(p["closing"]), _v3(t["closing"]), f"{e['closing_deg']:.0f}", "unit / deg", "base", src],
        ["approach", _v3(p["approach"]), _v3(t["approach"]), f"{e['approach_deg']:.0f}", "unit / deg", "base", src],
        ["confidence (peak score)", f"{p['peak']:.2f}", "1.00", "-", "0-1", "-", src],
        ["instruction score (sel)", f"{p['sel']:.2f}", "-", "-", "0-1", "-", src],
        ["candidates decoded", str(len(d.record["grasps"])), "1", "-", "count", "-", src],
        ["width / hold width", "not predicted", "-", "-", "m", "-", "-"],
        ["motion after contact", "not predicted", "none (grasp)", "-", "unit", "base", "-"],
    ]


def panel_e(ax, d: PageData) -> None:
    ax.axis("off")
    head = ["field", "pred", "truth", "error", "unit", "frame", "source"]
    tab = ax.table(
        cellText=table_rows(d),
        colLabels=head,
        loc="upper center",
        cellLoc="left",
        colLoc="left",
        colWidths=[0.17, 0.2, 0.2, 0.08, 0.1, 0.07, 0.14],
    )
    tab.auto_set_font_size(False)
    tab.set_fontsize(7)
    tab.scale(1, 1.25)
    ax.text(
        0,
        0.02,
        "yellow = field filled from the truth: none in this record (nothing is filled)",
        fontsize=7,
        bbox={"fc": YELLOW, "ec": "none"},
        transform=ax.transAxes,
    )
