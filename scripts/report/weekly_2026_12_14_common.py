"""Helpers of the review of 14 - 20 Dec 2026 (AFFO-86): the layout of the review of 7 - 13 Dec (`weekly_2026_12_07_en_common`: head, points, foot)
plus `fig`, a figure with a one-line caption that says what to look at. The cells run in the notebook of `weekly_2026_12_14_media.SETUP`.
"""

from weekly_2026_12_07_en_common import EXP, REC, foot, head, points

__all__ = ["EXP", "REC", "fig", "foot", "head", "points"]

W14 = "report/media/weekly_2026_12_14/"
S61 = "report/media/s6_1_truth_audit/"
MAP = "report/media/affordance_map_report/figs/"


def fig(md, code, path: str, caption: str, width: int = 1100) -> None:
    """A static figure by path (>= 1600 px wide) and, under it, the caption."""
    code(f'show("{path}", {width})')
    md(f"<sub>*{caption}*</sub>")
