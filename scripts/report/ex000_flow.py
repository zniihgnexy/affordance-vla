"""Figure 0.1 of the review of 7 - 13 Dec 2026: the pipeline, with every experiment of the week on the link it tests."""

from __future__ import annotations

from ex000_style import FAIL, INK, MUTED, NOLINE, PASS, figure, save, sub
from matplotlib.markers import MarkerStyle
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

STAGES = [
    ("Input", "2 cameras +\ninstruction"),
    ("Map", "dense affordance\nmap (3D layers)"),
    ("Record", "decoded contact,\nclosing, approach"),
    ("Plan", "21-number plan\nfor the policy"),
    ("Policy", "VLA, plan enters\nthrough FiLM"),
    ("Action", "gripper path"),
    ("Outcome", "task success"),
]
# (label, issue, stage index or (first, last), colour; None = half green / half red)
TAGS = [
    ("S4-0 test set", "AFFO-62", 0, FAIL),
    ("S2-1 map heads", "AFFO-54", 1, FAIL),
    ("S4-1 category labels", "AFFO-63", 1, None),
    ("S5-2 route B", "AFFO-71", 1, PASS),
    ("S5-3 route A", "AFFO-72", 1, FAIL),
    ("S1-1 map format", "AFFO-52", 2, PASS),
    ("S1-2 interface", "AFFO-53", 3, NOLINE),
    ("S2-2 injection", "AFFO-55", 4, NOLINE),
    ("S3-1 plan content", "AFFO-59", 4, NOLINE),
]
SPANS = [  # experiments that run the whole chain
    ("S3-2 end to end + R0", "AFFO-60/65", (1, 6), NOLINE),
    ("S5-1 four groups, closed loop", "AFFO-66", (0, 6), FAIL),
    ("S5-4 new map heads in the loop (under review)", "AFFO-73", (0, 6), NOLINE),
]


def _dot(ax, x, y, colour, r=0.085):
    """A round marker (a scatter marker, so it stays round on unequal axes); colour None = half green, half red."""
    size = 15 * (r / 0.085) ** 2 * 11
    if colour is None:
        for fill, c in (("left", PASS), ("right", FAIL)):
            ax.plot([x], [y], marker=MarkerStyle("o", fillstyle=fill), ms=size**0.5, color=c, mec="none")
    else:
        ax.plot([x], [y], marker="o", ms=size**0.5, color=colour, mec=colour)


def flow_figure(out):
    fig = figure(8.6)
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.84])
    ax.set_xlim(-0.1, 7.1)
    ax.set_ylim(-5.3, 1.35)
    ax.axis("off")
    for i, (name, desc) in enumerate(STAGES):
        ax.add_patch(
            FancyBboxPatch(
                (i + 0.04, 0.2), 0.84, 0.95, boxstyle="round,pad=0.02,rounding_size=0.08", fc="white", ec=INK, lw=1.8
            )
        )
        ax.text(i + 0.46, 0.93, name, ha="center", va="center", fontsize=13.5, weight="bold", color=INK)
        ax.text(i + 0.46, 0.5, desc, ha="center", va="center", fontsize=10.5, color=MUTED, linespacing=1.15)
        if i < len(STAGES) - 1:
            ax.add_patch(
                FancyArrowPatch(
                    (i + 0.9, 0.67), (i + 1.02, 0.67), arrowstyle="-|>", mutation_scale=18, color=INK, lw=1.8
                )
            )
    rows: dict[int, int] = {}
    for label, issue, stage, colour in TAGS:
        k = rows.get(stage, 0)
        rows[stage] = k + 1
        y = -0.3 - 0.52 * k
        _dot(ax, stage + 0.14, y, colour)
        ax.text(stage + 0.27, y + 0.06, label, va="center", fontsize=10.5, color=INK)
        ax.text(stage + 0.27, y - 0.17, issue, va="center", fontsize=9.5, color=MUTED)
    y0 = -2.6
    for j, (label, issue, (a, b), colour) in enumerate(SPANS):
        y = y0 - 0.78 * j
        ax.add_patch(
            FancyBboxPatch(
                (a + 0.04, y - 0.2),
                b - a + 0.84,
                0.4,
                boxstyle="round,pad=0.01,rounding_size=0.18",
                fc="white",
                ec=colour,
                lw=3,
            )
        )
        _dot(ax, a + 0.28, y, colour, 0.1)
        ax.text(a + 0.46, y, f"{label}   {issue}", va="center", fontsize=11.5, color=INK, weight="bold")
    legend = ((PASS, "passed the line registered for it", 0.0, -4.7), (FAIL, "did not pass", 2.5, -4.7),
              (NOLINE, "diagnostic or selection (no line), or under review", 3.9, -4.7), (None, "S4-1: mug passed, drawer did not", 0.0, -5.15))  # fmt: skip
    for colour, text, x, y in legend:
        _dot(ax, x + 0.07, y, colour)
        ax.text(x + 0.2, y, text, va="center", fontsize=10.8, color=INK)
    fig.suptitle(
        "The pipeline and what each experiment of the week tested",
        x=0.01,
        ha="left",
        y=0.975,
        fontsize=15,
        weight="bold",
        color=INK,
    )
    sub(
        fig,
        "one affordance-map pipeline, tested link by link and then end to end on a mug the base policy has not seen; main test bed: mug, grasp the handle",
    )
    return save(fig, out)


if __name__ == "__main__":
    import ex000_data as X

    print(flow_figure(X.FIGS / "fig_0_1_flow.png"))
