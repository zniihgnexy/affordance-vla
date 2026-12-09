"""Figure 0 of the review of 30 Nov - 6 Dec 2026: the Pipeline v4 figure with the week's experiments marked on it.

    PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH python scripts/report/weekly_2026_11_30_figure.py

Reads report/media/pipeline_overview/v4_model.png (the simple v4 figure of 3 Dec); writes
report/media/weekly_2026_11_30/overview/v4_week_map.png. The badge positions are pixel positions in the
3282 x 954 source image (boxes of the figure), and the labels are the sections of the notebook.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "report/media/pipeline_overview/v4_model.png"
OUT = ROOT / "report/media/weekly_2026_11_30/overview/v4_week_map.png"

# (badge, x, y in source pixels, colour): where on the figure the experiment's question sits
BADGES = (
    ("A", 1300, 600, "#2a7f62"),    # Mac replay of labels: the "one 3D map per category" label source
    ("B", 1850, 590, "#2a7f62"),    # interaction sphere on parts
    ("C", 1850, 690, "#2a7f62"),    # interaction sphere on objects
    ("D", 2900, 20, "#c0392b"),     # does the action obey the plan (AFFO-20)
    ("E", 2337, 262, "#c0392b"),    # closed-loop plan -> contact -> action on the desk (AFFO-34)
)
LEGEND = (
    ("A", "Mac replay: demonstration + interaction label (RoboCasa365)", "#2a7f62"),
    ("B", "3D interaction sphere, parts (drawer, door, knob, faucet)", "#2a7f62"),
    ("C", "3D interaction sphere, objects (pick-and-place)", "#2a7f62"),
    ("D", "does the action obey the plan? (kitchen, ORACLE plan)", "#c0392b"),
    ("E", "closed loop: how exact must the contact be? (desk, ORACLE plan)", "#c0392b"),
)


def main() -> None:
    image = mpimg.imread(SRC)
    height, width = image.shape[:2]
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.imshow(image)
    ax.axis("off")
    for name, x, y, colour in BADGES:
        ax.text(x, y, name, ha="center", va="center", fontsize=15, fontweight="bold", color="white",
                bbox={"boxstyle": "circle,pad=0.3", "fc": colour, "ec": "white", "lw": 2})
    for row, (name, text, colour) in enumerate(LEGEND):
        y = height * (0.50 + 0.065 * row)
        ax.text(width * 0.745, y, name, ha="center", va="center", fontsize=9, fontweight="bold", color="white",
                bbox={"boxstyle": "circle,pad=0.25", "fc": colour, "ec": "none"})
        ax.text(width * 0.76, y, text, ha="left", va="center", fontsize=8.5)
    fig.tight_layout(pad=0.2)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=100, bbox_inches="tight")
    print("wrote", OUT, OUT.stat().st_size // 1024, "kB")


if __name__ == "__main__":
    main()
