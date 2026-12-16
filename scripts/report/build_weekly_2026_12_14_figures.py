"""Draw the figures made for the review of 14 - 20 Dec 2026 (AFFO-86) into report/media/weekly_2026_12_14/.

From the repository root, Mac, env `affordance-vla-sim` (no GPU, no server):
    export PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH PYTHONPATH=$PWD:$PWD/scripts/report
    python scripts/report/build_weekly_2026_12_14_figures.py

0.1 timeline, 2.1 pipeline map, 4.1 branch merge, 5.1 direction edit (illustration), and 3.1 = the one-frame figure of S6-1
(`report/media/s6_1_truth_audit/02_one_frame.png`, 1573 px) enlarged to 1800 px width (Lanczos; the original is not changed).
"""

from pathlib import Path

import weekly_2026_12_14_figs as F
from PIL import Image
from weekly_2026_12_14_edit_fig import edit_figure

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "report/media/weekly_2026_12_14"
WIDTH = 1800


def enlarge(src: Path, dst: Path, width: int = WIDTH) -> Path:
    im = Image.open(src)
    im.resize((width, round(im.height * width / im.width)), Image.LANCZOS).save(dst)
    return dst


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for path in (
        F.timeline_figure(OUT / "fig_0_1_timeline.png"),
        F.pipeline_map_figure(OUT / "fig_2_1_pipeline.png"),
        F.merge_figure(OUT / "fig_4_1_merge.png"),
        edit_figure(OUT / "fig_5_1_edit.png", ROOT),
        enlarge(ROOT / "report/media/s6_1_truth_audit/02_one_frame.png", OUT / "fig_3_1_one_frame.png"),
    ):
        print("wrote", path, Image.open(path).size)


if __name__ == "__main__":
    main()
