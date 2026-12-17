"""S5 offline benchmark, step 1 (CPU, software rendering): export the first frame of the S4-0 episodes of some cells.

One `<cell>_<index>.npz` per episode under `$W/<out>/frames/` (layout: `sim/s5_bench_frames.py`). Existing
files are kept, so a shard can be re-run. Shards split the episode indices: `--shard 2/4` takes the indices i with
i % 4 == 2. `--range 60 90 --subdir frames_dev` makes the development frames (indices after the
benchmark's 0-59: other seeds, same cells), which the registration may be tuned on; the benchmark frames may not.

  source envs/server/robocasa365_env.sh
  PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/s5_bench_export.py \
      --config configs/affordance/s5_bench.yaml --cells M_seen --shard 0/4
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from affordance_vla.affordance import category as cat
from affordance_vla.config import load_config, resolved
from affordance_vla.sim.rc365_policy_io import episode_seed
from affordance_vla.sim.rc365_variants import VariantEnv, load_variants
from affordance_vla.sim.s5_bench_frames import export_frame

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/affordance/s5_bench.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--cells", nargs="*", help="default: the cells of the config")
    ap.add_argument("--shard", default="0/1", help="k/n: the episode indices i with i %% n == k")
    ap.add_argument("--limit", type=int, help="only the first N indices of the shard (a smoke test)")
    ap.add_argument("--range", nargs=2, type=int, metavar=("FIRST", "END"), help="episode indices FIRST..END-1")
    ap.add_argument("--subdir", default="frames", help="frames (the benchmark) or frames_dev (development frames)")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    k, n = (int(x) for x in args.shard.split("/"))
    out = work / cfg["out"] / args.subdir
    out.mkdir(parents=True, exist_ok=True)
    (out.parent / f"export_config_shard{k}of{n}.json").write_text(
        json.dumps(resolved(cfg, args.config, args.set, REPO), indent=1)
    )
    stats = json.loads((work / cfg["plan_stats"]).read_text())
    models = {kind: cat.load_model(work / path) for kind, path in cfg["models"].items()}
    for variant in load_variants(REPO / cfg["conditions"], args.cells or cfg["cells"]):
        kind = "mug_handle" if variant.category else "drawer_handle"
        venv = VariantEnv(variant)
        try:
            done = 0
            first, end = args.range or (0, cfg["episodes"])
            for index in range(first + k, end, n):
                target = out / f"{variant.label}_{index:03d}.npz"
                if target.exists():
                    continue
                if args.limit is not None and done >= args.limit:
                    break
                seed = episode_seed(cfg["base_seed"], variant.task, index)
                frame = export_frame(venv, variant, index, seed, models[kind], stats)
                np.savez_compressed(target.with_suffix(".tmp.npz"), **frame)
                target.with_suffix(".tmp.npz").rename(target)
                done += 1
                print(variant.label, index, seed, frame["target_name"], flush=True)
        finally:
            venv.close()


if __name__ == "__main__":
    main()
