"""S5-3 (CPU, software rendering): which kitchen (layout, style), object instance and scale each benchmark frame shows.

The benchmark files do not record the kitchen. This resets the S4-0 variant environment with each frame's seed (as
`s5_bench_export.py` did) and writes `<out>/check/bench_scenes.json`: per frame name {layout_id, style_id, instance,
scale, seed}. `s5_3_check_split.py` compares it with the training demonstrations.

  source envs/server/robocasa365_env.sh
  PYTHONPATH=$W/repos/starVLA_rc365:. "$RC365_PYTHON" scripts/rc365/s5_3_bench_scenes.py \
      --config configs/affordance/s5_3_point.yaml
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from affordance_vla.config import load_config
from affordance_vla.sim.rc365_plan_oracle import inner_env
from affordance_vla.sim.rc365_policy_io import episode_seed
from affordance_vla.sim.rc365_variants import VariantEnv, load_variants

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/affordance/s5_3_point.yaml")
    ap.add_argument("--cells", nargs="*", default=["M_seen", "M_tall_thin", "D_seen"])
    args = ap.parse_args()
    cfg = load_config(REPO / args.config)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    bench_cfg = load_config(REPO / "configs/affordance/s5_bench.yaml")
    out = work / cfg["out"] / "check"
    out.mkdir(parents=True, exist_ok=True)
    scenes = {}
    for variant in load_variants(REPO / bench_cfg["conditions"], args.cells):
        venv = VariantEnv(variant)
        try:
            for index in range(bench_cfg["episodes"]):
                seed = episode_seed(bench_cfg["base_seed"], variant.task, index)
                venv.reset(seed=seed)
                meta = inner_env(venv).get_ep_meta()
                desc = venv.describe()
                scenes[f"{variant.label}_{index:03d}"] = {
                    "layout_id": meta["layout_id"],
                    "style_id": meta["style_id"],
                    "seed": seed,
                    "instance": desc.get("instance"),
                    "scale": desc.get("object_scale"),
                    "handle": desc.get("handle"),
                }
        finally:
            venv.close()
        print(variant.label, "done", flush=True)
    (out / "bench_scenes.json").write_text(json.dumps(scenes, indent=1))


if __name__ == "__main__":
    main()
