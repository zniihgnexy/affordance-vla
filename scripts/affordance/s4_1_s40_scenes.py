"""S4-1 round 2: the category label of S4-0's new conditions, read from scenes alone (server, CPU only, no demo).

For every cell: the first `--n` scenes by seed order (`rc365_policy_io.episode_seed(4000, task, i)`), built with
`rc365_variants.VariantEnv`, labelled by `rc365_category_scene.label_scene` and written under
`<run>/s40_scenes/<cell>/scene_<i>/` (maps, rgb, label, geometry numbers). `<run>/s40_scenes/summary.json` lists the
numbers of every scene. Read by `s4_1_review_figures.py --stage pages` (instance pages) and the summary table.

  source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
  "$RC365_PYTHON" scripts/affordance/s4_1_s40_scenes.py --config configs/affordance/s4_1_category.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import traceback
from pathlib import Path

from affordance_vla.affordance import category as cat
from affordance_vla.config import load_config
from affordance_vla.sim import rc365_category_scene as cs
from affordance_vla.sim.rc365_policy_io import episode_seed
from affordance_vla.sim.rc365_variants import VariantEnv, load_variants

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"
CONDITIONS = "configs/rc365/s4_0/conditions.yaml"
BASE_SEED = 4000
CELLS = ["M_seen", "M_tall_thin", "M_short_wide", "M_long_handle", "D_seen", "D_handle_small", "D_handle_large"]
# no pretrain OpenDrawer demonstration shows these handle models (S4-0 `heldout_handle`, the six the lead named first)
NO_DEMO_HANDLES = [
    "CabinetHandle020",
    "CabinetHandle022",
    "CabinetHandle036",
    "CabinetHandle037",
    "CabinetHandle040",
    "CabinetHandle041",
]
OTHER_HANDLES = [
    "CabinetHandle001",
    "CabinetHandle003",
    "CabinetHandle006",
    "CabinetHandle010",
    "CabinetHandle013",
    "CabinetHandle014",
    "CabinetHandle043",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--n", type=int, default=4, help="scenes per cell, by seed order")
    ap.add_argument("--cells", nargs="*", help="cell labels (M_seen, D_handle_small, D_CabinetHandle020, ...)")
    ap.add_argument("--no-other-handles", action="store_true", help="skip the seven held-out handles with demos")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    root = work / cfg["out"] / "s40_scenes"
    models = {k: cat.load_model(work / cfg["out"] / "model" / f"{k}.npz") for k in ("mug_handle", "drawer_handle")}
    by_label = {v.label: v for v in load_variants(REPO / CONDITIONS, CELLS)}
    handles = NO_DEMO_HANDLES + ([] if args.no_other_handles else OTHER_HANDLES)
    by_label |= {f"D_{h}": cs.handle_variant(h) for h in handles}
    wanted = args.cells or list(by_label)
    rows = json.loads((root / "summary.json").read_text()) if (root / "summary.json").exists() else {}
    for label in wanted:
        variant = by_label[label]
        model = models[cs.KIND_OF_PLATFORM[variant.platform]]
        venv = VariantEnv(variant)
        for i in range(args.n):
            seed = episode_seed(BASE_SEED, variant.task, i)
            target = root / label / f"scene_{i}"
            if (target / "numbers.json").exists():  # never overwrite a finished scene
                continue
            try:
                sample = cs.label_scene(venv, seed, model, cfg)
                cs.save_scene(sample, target)
                rows.setdefault(label, {})[str(i)] = sample["numbers"]
                n = sample["numbers"]
                print(
                    label,
                    i,
                    seed,
                    n["instance"],
                    "d=%.2fcm on_part=%s axis=%.0f"
                    % (n["contact_to_surface_cm"], n["on_part"], n["closing_vs_handle_axis_deg"]),
                    flush=True,
                )
            except Exception:
                print(label, i, seed, "FAILED", traceback.format_exc().splitlines()[-3:], flush=True)
        venv.close()
        root.mkdir(parents=True, exist_ok=True)
        (root / "summary.json").write_text(json.dumps(rows, indent=1, default=float))


if __name__ == "__main__":
    main()
