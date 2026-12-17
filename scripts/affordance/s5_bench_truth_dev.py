"""Write `truth_dev/<name>.json` for the development frames (`frames_dev/`), to score them like the benchmark.

python scripts/affordance/s5_bench_truth_dev.py --root $W/runs/rc365_category/s5_bench_v1
"""

from __future__ import annotations

import argparse
from pathlib import Path

from affordance_vla.affordance import s5_bench as bench


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True)
    args = ap.parse_args()
    root = Path(args.root)
    (root / "truth_dev").mkdir(exist_ok=True)
    files = sorted((root / "frames_dev").glob("*.npz"))
    for p in files:
        bench.write_truth(p, root / "truth_dev")
    print(len(files), "truth files ->", root / "truth_dev")


if __name__ == "__main__":
    main()
