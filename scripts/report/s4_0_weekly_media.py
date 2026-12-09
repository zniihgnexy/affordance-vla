"""Collect the media of the weekly section of the S4-0 hard test set (AFFO-62) from the gallery notebook's media.

Copies the summary page, the overview, the condition samples and, per platform, the strip of the FIRST episode (lowest
index) that the seen cell solved and the platform's first non-seen cell failed (a rule, not a pick by looks), and makes
the "watch one episode" video of the M platform's pair. From the repository root, project environment:
    python scripts/report/s4_0_weekly_media.py --eval $W/runs/rc365_category/s4_0_v1/eval
Output: report/media/weekly_2026_12_07/category_test_set/
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from affordance_vla.analysis.s4_0_draw import Episode  # noqa: E402
from affordance_vla.analysis.s4_0_kitchen_match import matched_indices  # noqa: E402
from affordance_vla.analysis.s4_0_render import failure_of, read_rows  # noqa: E402
from affordance_vla.analysis.s4_0_video import side_by_side  # noqa: E402

GALLERY = Path("report/media/s4_0_gallery")
OUT = Path("report/media/weekly_2026_12_07/category_test_set")
PAIRS = {"M": ("M_seen", "M_tall_thin"), "D": ("D_seen", "D_heldout_handle")}


def first_flip(rows: list[dict], seen: str, cell: str) -> int:
    """Lowest index the seen cell solved and this cell failed, among the episodes with the seen cell's kitchen."""
    won = {(r["condition"], r["index"]): r["success"] for r in rows}
    same = matched_indices(rows, seen, cell)
    return next(i for i in range(60) if i in same and won.get((seen, i)) and won.get((cell, i)) is False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval", required=True, type=Path)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ("summary.jpg", "overview.jpg", "condition_samples.jpg"):
        shutil.copy(GALLERY / name, OUT / name)
    rows = read_rows(args.eval)
    by_key = {(r["condition"], r["index"]): r for r in rows}
    for platform, (seen, cell) in PAIRS.items():
        index = first_flip(rows, seen, cell)
        shutil.copy(GALLERY / "pairs" / f"{cell}_{index:02d}.jpg", OUT / f"{platform}_{cell}_{index:02d}_strip.jpg")
        if platform == "M":
            episodes = [(Episode(args.eval / by_key[(c, index)]["gallery"]), failure_of(by_key[(c, index)]))
                        for c in (seen, cell)]
            print("wrote", side_by_side(episodes, OUT / f"{seen}_vs_{cell}_{index:02d}.mp4"), "index", index)


if __name__ == "__main__":
    main()
