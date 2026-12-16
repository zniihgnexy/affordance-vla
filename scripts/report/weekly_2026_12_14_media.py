"""Set-up cell of the review of 14 - 20 Dec 2026 (AFFO-86): media by path, as in the review of 30 Nov (`weekly_2026_11_30_media.SETUP`).

`SETUP` is the first code cell, `CHECK` the last. `W14` is the folder of the figures drawn for this review
(`report/media/weekly_2026_12_14/`); `show(path, width)` displays one tracked figure by path (a missing file stops the execution).
The review computes no new experiment number.
"""

from weekly_2026_11_30_media import CHECK
from weekly_2026_11_30_media import SETUP as _MEDIA_BY_PATH

__all__ = ["CHECK", "SETUP"]

SETUP = (
    _MEDIA_BY_PATH
    + '''

W14 = ROOT / "report/media/weekly_2026_12_14"


def show(path, width=1100):  # one tracked figure, linked by path
    display(Image(filename=str(ROOT / path), width=width))
'''
)
