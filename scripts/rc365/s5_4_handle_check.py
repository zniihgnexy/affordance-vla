"""S5-4: is the true contact still on the handle where route B reads ~50 deg away round the mug body (AFFO-71's open question)?

For every frame of a cell: the angle round the fitted body between the read (route B's selected contact) and the true contact, the
distance from the true contact to the nearest observed handle point (the competing region of `ReadConfig`) and to the nearest
observed point, the heights. Plain numbers, no threshold is applied here. One command; reads only S5-1's episode-start frames and
S5-4's plan files; writes `handle_check.json` (+ `.npz`, the geometry to draw it).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from affordance_vla.affordance import category as cat  # noqa: E402
from affordance_vla.affordance import s5_4_plans as plans  # noqa: E402
from affordance_vla.config import load_config  # noqa: E402
from affordance_vla.plan.rc365_map_plan import Framed, s2_1_pose  # noqa: E402

W = Path("/mnt/nas/xinyizheng/affordance_vla")


def wrap_deg(a: float) -> float:
    return float((a + 180.0) % 360.0 - 180.0)


def one(model, cfg, frame: Path, plan: dict, geom: dict, stem: str) -> dict:
    m = plans.register_map(model, plans.load_inputs(frame), cfg)
    pose = s2_1_pose(np.asarray(plan["s21_R"], float), np.asarray(plan["s21_t"], float))
    truth = pose.from_world(Framed("world", np.asarray(plan["gt"]["contact_world"], float))).xyz
    rec = plan["record"]
    out = {"status": plan["status"], "read_cm": None}
    if rec is None or m is None:
        return out
    read = np.asarray(next(g for g in rec["grasps"] if g["id"] == rec["selected"])["point"], float)
    pts, handle = m["points"], m["handle"]
    cx, cy = (float(v) for v in m["centre_xy"])
    ang = lambda p: float(np.degrees(np.arctan2(p[1] - cy, p[0] - cx)))  # noqa: E731
    geom[stem] = {
        "points": pts,
        "handle": handle,
        "centre": np.asarray([cx, cy]),
        "radius": np.float64(m["radius"]),
        "truth": truth,
        "read": read,
    }
    d_all = np.linalg.norm(pts - truth, axis=1)
    d_handle = np.linalg.norm(pts[handle] - truth, axis=1) if handle.any() else np.array([np.nan])
    return {
        "status": plan["status"],
        "read_cm": 100 * float(np.linalg.norm(read - truth)),
        "round_body_deg": abs(wrap_deg(ang(truth) - ang(read))),
        "truth_to_handle_obs_cm": 100 * float(np.nanmin(d_handle)),
        "truth_to_any_obs_cm": 100 * float(d_all.min()),
        "read_to_handle_obs_cm": 100 * float(np.linalg.norm(pts[handle] - read, axis=1).min())
        if handle.any()
        else None,
        "n_handle_obs": int(handle.sum()),
        "truth_r_cm": 100 * float(np.hypot(truth[0] - cx, truth[1] - cy)),
        "body_r_cm": 100 * float(m["radius"]),
        "read_r_cm": 100 * float(np.hypot(read[0] - cx, read[1] - cy)),
        "truth_z": float(truth[2]),
        "read_z": float(read[2]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", default="M_tall_thin")
    ap.add_argument("--frames", type=Path, default=W / "runs/rc365_category/s5_1_v1/kpred/frames")
    ap.add_argument("--plans", type=Path, default=W / "runs/rc365_category/s5_4_v1/kpred_reg/plans")
    ap.add_argument("--out", type=Path, default=W / "runs/rc365_category/s5_4_v1/handle_check.json")
    args = ap.parse_args()
    bench = load_config(REPO / "configs/affordance/s5_bench.yaml")
    cfg = load_config(REPO / "configs/affordance/s5_register.yaml")
    model = cat.load_model(W / bench["models"]["mug_handle"])
    rows, geom = {}, {}
    for p in sorted(args.plans.glob(f"{args.cell}_*.json")):
        rows[p.stem] = one(model, cfg, args.frames / f"{p.stem}.npz", json.loads(p.read_text()), geom, p.stem)
    args.out.write_text(json.dumps(rows, indent=1))
    np.savez_compressed(args.out.with_suffix(".npz"), **{f"{k}/{n}": v for k, g in geom.items() for n, v in g.items()})
    print(len(rows), "frames ->", args.out)


if __name__ == "__main__":
    main()
