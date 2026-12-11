"""Helpers of the English review of 7 - 13 Dec 2026 (AFFO-76): every section is one screen, a title, one question, one big figure, 2 - 4 points,
a source line and a link. The cells they write run in the notebook whose first code cell is `weekly_2026_12_07_media.SETUP`
(`Image`, `display`, `EXD`, `T3`, `X0`, `R2X`, `V`, `R0`, `R2`, `static_png`).
"""

from __future__ import annotations

import re

REC = "docs/vla/"
EXP = "report/experiments/"


def head(md, number: str, title: str, issue: str, question: str, tests: str = "") -> None:
    """Section heading, the link of the pipeline it tests, and the one-sentence question."""
    md(f"## {number} · {title} ({issue})")
    md(f"**Question.** {question}" + (f"  \n*Link tested:* {tests}" if tests else ""))


def figure(code, name: str, width: int = 1100) -> None:
    """A static figure of the example (report/media/weekly_2026_12_07/example_000/figs)."""
    code(f'display(Image(filename=str(EXD / "{name}"), width={width}))')


def figure3d(code, expr: str, png: str) -> None:
    """An interactive plotly figure (the `expr` that builds it) and, collapsed below it, the static PNG exported from it."""
    code(f"{expr}.show()\nstatic_png({png!r})")


def points(md, *items: str) -> None:
    md("\n".join(f"- {i}" for i in items))


def foot(md, numbers: str, link: str = "") -> None:
    """The numbers' source (record or commit) and the link to the experiment's own notebook or record."""
    text = f"Numbers: {numbers}." + (f" Full record: {link}." if link else "")
    text = re.sub(
        r"(?<![`\w])((?:docs/vla|report/experiments)/[^\s`]+\.(?:md|ipynb))", r"`\1`", text
    )  # paths in code font (the globs contain *)
    md(f"<sub>{text}</sub>")
