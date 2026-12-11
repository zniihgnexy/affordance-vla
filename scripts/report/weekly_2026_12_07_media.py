"""Set-up cell of the review of 7 - 13 Dec 2026: media by path, plus the interactive 3D views.

`SETUP` is the first code cell. Images and videos are linked by path, exactly as in the review of 30 Nov
(`weekly_2026_11_30_media.SETUP`), so the notebook stays small; the section modules keep calling `Image(filename=...)`,
`display(...)` and `Video(...)`. The plotly figures of section 1 are drawn by `viz3d_review.py` and kept in the notebook as
plotly's own output type, which JupyterLab and VS Code draw. `CHECK` (the last cell) prints how many media files were shown.
"""

from weekly_2026_11_30_media import CHECK
from weekly_2026_11_30_media import SETUP as _MEDIA_BY_PATH

__all__ = ["CHECK", "SETUP"]

SETUP = (
    _MEDIA_BY_PATH
    + """

import sys  # noqa: E402

import plotly.io as pio  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts" / "report"))
import viz3d_review as V  # noqa: E402

pio.renderers.default = "plotly_mimetype"
R0 = ROOT / "report/media/2026-12-09_affordance_R0_review/bundle/episodes"
R2 = ROOT / "report/media/2026-12-11_affordance_R2_review/bundle/episodes"
S52 = ROOT / "report/media/s5_2_category_reg"
"""
)
