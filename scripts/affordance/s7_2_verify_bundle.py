"""S7-2: check the assembled bundle and the plan tables against the commanded direction of every kept sample (CPU).

  source envs/server/project_env.sh; export PYTHONPATH=$PWD
  python scripts/affordance/s7_2_verify_bundle.py --config configs/affordance/s7_2_directions.yaml

Writes `<out>/report/bundle_check.json` and exits 1 when a check fails: the bundle's `closing` / `approach` against the
sample's commanded direction (base frame at the event step) and against `format_check/plans_cf`, `plan_source`,
the `event_*` / `template_*` keys, and the episode lengths. Bundle episode i is the i-th kept sample in sorted order
(the order `s7_2_gen_directions.py --assemble` writes).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from affordance_vla.analysis.s7_2_bundle_check import plan_row, summary  # noqa: E402
from affordance_vla.config import load_config  # noqa: E402
from affordance_vla.sim.rc365_category_data import quat_to_mat  # noqa: E402

DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    out = Path(os.environ.get("W", DEFAULT_WORK_DIR)) / cfg["out"]
    task = cfg["directions"]["task"]
    bundle = out / "counterfactual/lerobot_dir" / task / "lerobot"
    tables = out / "format_check/plans_cf" / task
    attempts = sorted(out.glob("counterfactual/attempts/*.json"))
    kept = sorted((r for p in attempts for r in json.loads(p.read_text()) if r.get("kept")), key=lambda r: r["sample"])
    meta = [json.loads(x) for x in (bundle / "meta/episodes.jsonl").read_text().splitlines() if x.strip()]
    rows, bad_length = [], 0
    for i, r in enumerate(kept):
        sdir = out / "counterfactual/samples" / task / r["sample"]
        with np.load(sdir / "sample.npz") as z:
            states, length = z["state"], len(z["state"])
        bad_length += int(meta[i]["length"] != length)
        with np.load(bundle / "category_labels" / f"episode_{i:06d}.npz", allow_pickle=True) as lab:
            lab = {k: lab[k] for k in lab.files}
        with np.load(tables / f"episode_{i:06d}.npz", allow_pickle=True) as tab:
            tab = {k: tab[k] for k in tab.files}
        rows.append(plan_row(lab, tab, r["plan_world"], quat_to_mat(states[int(lab["event_step"]), 3:7])))
    result = summary(rows, bad_length) | {"bundle_episodes": len(meta), "kept_samples": len(kept)}
    (out / "report").mkdir(exist_ok=True)
    (out / "report/bundle_check.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    sys.exit(0 if result["passed"] and len(meta) == len(kept) else 1)


if __name__ == "__main__":
    main()
