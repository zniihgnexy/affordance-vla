"""S5 offline benchmark, step 2: write the truth files and `manifest.json` (frame list, commit, SHA-256 of every file).

python scripts/affordance/s5_bench_manifest.py --config configs/affordance/s5_bench.yaml   # run where numpy is
python scripts/affordance/s5_bench_manifest.py --verify                                    # re-check the hashes
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from affordance_vla.affordance import s5_bench as bench
from affordance_vla.config import git_commit, load_config

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/affordance/s5_bench.yaml")
    ap.add_argument("--verify", action="store_true", help="only re-check the hashes of an existing manifest")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config)
    root = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla")) / cfg["out"]
    if args.verify:
        bad = bench.verify_manifest(root)
        print("hashes match" if not bad else f"MISMATCH: {bad}")
        raise SystemExit(1 if bad else 0)
    manifest = bench.build_manifest(root, git_commit(REPO), cfg["cells"], cfg["episodes"])
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(manifest["n_frames"], "frames ->", root / "manifest.json")


if __name__ == "__main__":
    main()
