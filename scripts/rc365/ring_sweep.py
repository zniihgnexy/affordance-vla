"""The interaction sphere swept along the whole travel of every OpenDrawer scene; the scene table and the figures
(AFFO-45; server, CPU only).

Replays the saved initial state of every pretrain OpenDrawer demonstration (no policy), reads the handle, builds
the candidates, sweeps and writes under <out>: `scenes/ep<N>.json` (one per scene: table row, every candidate's
feasibility, the record), `scene_table.csv`, `summary.json`, the distribution figure and the recommended scenes with
their overlay pictures. Scenes already done are skipped. Settings: configs/rc365_ring_drawer/sweep_v1.yaml.

  source envs/server/project_env.sh rc365
  "$RC365_PYTHON" scripts/rc365/ring_sweep.py --config configs/rc365_ring_drawer/sweep_v1.yaml [--set workers=8]
  ... --table-only      # rebuild the table, figures and picks from the scenes already on disk
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
import traceback
from dataclasses import asdict
from pathlib import Path

import yaml

from affordance_vla.config import load_config, resolved
from affordance_vla.sim import robocasa365 as rc
from affordance_vla.sim.ring_scene import scene_result

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"


def worker(episodes: list[int], cfg: dict, ds: str, out: str) -> None:
    out_dir = Path(out)
    ds_path = Path(ds)
    env = rc.make_env(ds_path)
    for ep in episodes:
        target = out_dir / "scenes" / f"ep{ep:04d}.json"
        if target.exists():
            continue
        began = time.time()
        try:
            rc.reset_to_episode(env, rc.load_episode(ds_path, ep, actions=False))
            res = scene_result(env, ep, cfg)
            payload = {
                "row": res["row"],
                "record": None if res["record"] is None else res["record"].to_dict(),
                "feasibility": {k: asdict(v) for k, v in res["feasibility"].items()},
                "grasps": {k: asdict(v) for k, v in res["grasps"].items()},
            }
            target.write_text(json.dumps(payload))
            row = res["row"]
            print(f"ep {ep}: {row['handle_model']} loop={row['is_loop']} {time.time() - began:.0f}s", flush=True)
        except Exception:  # recorded, never skipped silently: the table counts these files
            (out_dir / "errors").mkdir(exist_ok=True)
            (out_dir / "errors" / f"ep{ep:04d}.txt").write_text(traceback.format_exc())
            print(f"ep {ep}: FAILED", flush=True)
    env.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/rc365_ring_drawer/sweep_v1.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--table-only", action="store_true")
    args = ap.parse_args()
    cfg_path = REPO / args.config if not Path(args.config).is_absolute() else Path(args.config)
    cfg = load_config(cfg_path, args.set)
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    out = work / cfg["out"]
    (out / "scenes").mkdir(parents=True, exist_ok=True)
    (out / "sweep_config.yaml").write_text(yaml.safe_dump(resolved(cfg, args.config, args.set, REPO)))
    ds = rc.dataset_dir(work / cfg["data_root"], cfg["task"], cfg["split"])
    episodes = sorted(int(p.name.split("_")[1]) for p in (ds / "extras").glob("episode_*"))
    if not args.table_only:
        n = min(cfg["workers"], len(episodes))
        print(f"{len(episodes)} scenes, {n} workers -> {out}", flush=True)
        with mp.get_context("spawn").Pool(n) as pool:
            pool.starmap(worker, [(episodes[k::n], cfg, str(ds), str(out)) for k in range(n)])
    from affordance_vla.analysis.ring_report import build_report

    build_report(out, cfg, ds, REPO)


if __name__ == "__main__":
    main()
