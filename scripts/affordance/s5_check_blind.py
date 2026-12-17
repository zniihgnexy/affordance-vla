"""Check that B-geo does not read any simulator instance information (acceptance criterion 2 of AFFO-71).

For every frame of the benchmark: write a copy that holds ONLY the input keys (`s5_bench.load_inputs`: images, depth,
cameras, the instruction, the base pose, the pixel hash, the cell name, the index and the seed), run B-geo on the copy
and on the original frame file, and compare the two prediction files byte for byte. Equal on all frames means the
result does not depend on the instance name, the poses, the segmentation, the target mask or the truth record, which
the copy does not have. Also prints the keys the copy holds. Exits 1 on any difference.

  python scripts/affordance/s5_check_blind.py --root $W/runs/rc365_category/s5_bench_v1 [--limit 12]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import tempfile
from pathlib import Path

import numpy as np

from affordance_vla.affordance import category as cat
from affordance_vla.affordance import s5_bench as bench
from affordance_vla.config import load_config

REPO = Path(__file__).resolve().parents[2]


def load_runner():
    spec = importlib.util.spec_from_file_location("s5_2_register", REPO / "scripts/affordance/s5_2_register.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--config", default="configs/affordance/s5_register.yaml")
    ap.add_argument("--cells", nargs="*", default=["M_seen", "M_tall_thin"])
    ap.add_argument("--frames", default="frames", help="frames (the benchmark) or frames_dev")
    ap.add_argument("--limit", type=int, default=0, help="only the first N frames of each cell")
    args = ap.parse_args()
    runner, cfg = load_runner(), load_config(REPO / args.config)
    root = Path(args.root)
    work = root.parents[2]
    model = cat.load_model(work / load_config(REPO / "configs/affordance/s5_bench.yaml")["models"]["mug_handle"])
    differ, checked = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        for cell in args.cells:
            files = [p for p in sorted((root / args.frames).glob(f"{cell}_*.npz"))][: args.limit or None]
            for path in files:
                inputs = bench.load_inputs(path)
                stripped = Path(tmp) / path.name
                np.savez(stripped, **inputs)
                full = json.dumps(runner.run_geo(model, path, cfg), sort_keys=True)
                blind = json.dumps(runner.run_geo(model, stripped, cfg), sort_keys=True)
                checked += 1
                if full != blind:
                    differ.append(path.stem)
    print("keys of the stripped frame:", sorted(inputs))
    print(f"{checked} frames checked, {len(differ)} differ", differ[:10])
    raise SystemExit(1 if differ else 0)


if __name__ == "__main__":
    main()
