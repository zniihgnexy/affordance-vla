"""Shared look of the figures of the review of 7 - 13 Dec 2026 (standard v1: truth green, model red, plan blue, gripper orange, candidates grey).

Static figures are 12 in x dpi 150 = 1800 px wide with 11.5 pt text (23 px), so they stay readable (>= 14 px) at the
notebook's full width of about 1100 px. Interactive 3D figures (plotly) are also exported as a PNG by headless Chrome (`export_png`):
no extra package, WebGL through SwiftShader.
"""

from __future__ import annotations

import subprocess
import tempfile
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TRUTH, MODEL, PLAN, GRIPPER, CAND = "#1a9850", "#d73027", "#4575b4", "#f28e2b", "#8c8c8c"
INK, MUTED, PAPER = "#1f2430", "#6b7280", "#faf8f5"
PASS, FAIL, NOLINE = "#1a9850", "#d73027", "#9aa0a6"
FIG_W, DPI = 12.0, 150
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

plt.rcParams.update(
    {
        "font.size": 11.5,
        "axes.titlesize": 13,
        "axes.labelsize": 12,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "figure.facecolor": PAPER,
        "axes.facecolor": PAPER,
        "savefig.facecolor": PAPER,
        "axes.edgecolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.family": "DejaVu Sans",
    }
)


def figure(height: float, **kw):
    """A figure 12 in wide (1800 px when saved with `save`)."""
    return plt.figure(figsize=(FIG_W, height), **kw)


def save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path


def export_png(fig, path: Path, width: int = 1800, height: int = 1000, scale: float = 1.0) -> Path:
    """Static PNG of a plotly figure with headless Chrome (the same HTML the notebook shows). With `scale` > 1 the figure is laid out on a canvas
    of width / scale by height / scale CSS pixels and rendered at `scale` device pixels per CSS pixel (the PNG is still width x height):
    a 3D scene is fitted to the shorter side of its canvas, so a narrower canvas gives larger objects."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.update_layout(width=round(width / scale), height=round(height / scale), font={"size": 22 / scale}, margin={"l": 0, "r": 0, "t": 90, "b": 0})
    fig.update_scenes(
        **{f"{a}axis_tickfont_size": 14 / scale for a in "xyz"},
        **{f"{a}axis_title_font_size": 16 / scale for a in "xyz"},
        **{f"{a}axis_nticks": 5 for a in "xyz"},
    )
    with tempfile.TemporaryDirectory() as tmp:
        html = Path(tmp) / "fig.html"
        fig.write_html(html, include_plotlyjs=True, config={"displayModeBar": False})
        subprocess.run(
            [CHROME, "--headless=new", "--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader",
             "--hide-scrollbars", f"--force-device-scale-factor={scale}", f"--window-size={round(width / scale)},{round(height / scale)}", "--virtual-time-budget=15000",
             f"--screenshot={path}", html.as_uri()],
            check=True, capture_output=True, timeout=120,
        )  # fmt: skip
    return path


def sub(fig, text: str, y: float = 0.918, width: int = 112, color: str = MUTED, size: float = 12) -> None:
    """Sub-title under the figure's headline, wrapped so that it never leaves the canvas."""
    fig.text(0.01, y, "\n".join(textwrap.wrap(text, width)), color=color, fontsize=size, va="top", linespacing=1.3)
