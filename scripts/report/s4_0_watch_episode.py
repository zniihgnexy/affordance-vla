"""Watch one S4-0 episode: the same seed in two cells side by side, from the recorded camera video (AFFO-62).

No simulator runs (CPU, seconds): the evaluation recorded both cameras, the gripper path and the action chunks of every
episode. Example (the seen mug and the tall-thin mug, kitchen of seed index 3):
    source envs/server/robocasa365_env.sh; export W=/mnt/nas/xinyizheng/affordance_vla PYTHONPATH=$PWD
    "$RC365_PYTHON" scripts/report/s4_0_watch_episode.py --eval $W/runs/rc365_category/s4_0_v1/eval \
        --cells M_seen M_tall_thin --index 3 \
        --out report/media/weekly_2026_12_07/category_test_set/M_seen_vs_tall_thin_03.mp4
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from affordance_vla.analysis.s4_0_draw import Episode  # noqa: E402
from affordance_vla.analysis.s4_0_render import failure_of, read_rows  # noqa: E402
from affordance_vla.analysis.s4_0_video import side_by_side  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval", required=True, type=Path, help="evaluation folder (episodes.jsonl, cell folders)")
    parser.add_argument("--cells", nargs="+", required=True, help="cell labels, left to right, e.g. M_seen M_tall_thin")
    parser.add_argument("--index", required=True, type=int, help="episode index (same kitchen in every cell)")
    parser.add_argument("--camera", default="left", choices=("left", "right"))
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows = {(r["condition"], r["index"]): r for r in read_rows(args.eval)}
    episodes = []
    for cell in args.cells:
        row = rows.get((cell, args.index))
        if row is None:
            raise SystemExit(f"no episode {cell} #{args.index} in {args.eval / 'episodes.jsonl'}")
        episodes.append((Episode(args.eval / row["gallery"]), failure_of(row)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    print("wrote", side_by_side(episodes, args.out, args.camera))


if __name__ == "__main__":
    main()
