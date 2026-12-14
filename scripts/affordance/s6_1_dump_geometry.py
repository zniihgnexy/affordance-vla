"""S6-1 step 1 (server, CPU only, software rendering): dump the mug geometry of the 120 mug frames of the S5 benchmark.

  source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD W=/mnt/nas/xinyizheng/affordance_vla
  "$RC365_PYTHON" scripts/affordance/s6_1_dump_geometry.py            # -> $W/runs/rc365_category/s6_1_v1/geom/
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from affordance_vla.affordance import category as cat
from affordance_vla.config import load_config
from affordance_vla.sim.s6_geom_dump import run

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/affordance/s5_bench.yaml")
    ap.add_argument("--cells", nargs="*", default=["M_seen", "M_tall_thin"])
    ap.add_argument("--out", default="runs/rc365_category/s6_1_v1/geom")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    models = {kind: cat.load_model(work / path) for kind, path in cfg["models"].items()}
    out = work / args.out
    checks = run(cfg, work, args.cells, out, models, REPO / cfg["conditions"])
    (out.parent / "geom_dump_check.json").write_text(json.dumps(checks, indent=1))
    worst = max(c["recompute_vs_file_m"] for c in checks)
    print(f"{len(checks)} frames, worst recompute-vs-file difference {worst:.2e} m")


if __name__ == "__main__":
    main()
