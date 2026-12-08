"""S1-1 Q-D: why does the 2D closing direction (cos2t, sin2t) plus depth lose the 3D closing line?

For each part sample, decodes the pixel-resolution maps WITHOUT the 3D layers and records which rule fixed the 3D line
(two-view plane intersection, or one view + the depth normal), the angle between the two views' back-projected planes,
the angle between the true approach and the surface normal at the peak, and the closing-line error, for several values
of the decoder's `min_plane_deg`. Writes <run>/roundtrip_v1/closing_diagnosis.csv and prints a summary.
"""

from __future__ import annotations

import argparse
import csv
import multiprocessing as mp
from pathlib import Path

import numpy as np
from roundtrip import load_sample

from affordance_vla.affordance import geometry as geo
from affordance_vla.affordance.decode import DecodeConfig, decode_maps
from affordance_vla.affordance.tables import group_by

MIN_PLANE_DEG = (3.0, 5.0, 15.0)
PARTS = ("door_handle", "drawer_handle", "faucet_handle", "knob")


def _angle(a, b) -> float:
    return float(np.degrees(np.arccos(min(1.0, abs(float(np.asarray(a) @ np.asarray(b)))))))


def rows_of(d: Path) -> list[dict]:
    views, truth = load_sample(d)
    if truth.part.role not in PARTS:
        return []
    g = truth.grasps[0]
    row = {"sample": d.name, "role": truth.part.role, "views_on_target": int(sum(truth.meta["contact_on_target"]))}
    for m in MIN_PLANE_DEG:
        cfg = DecodeConfig.for_patch(1, use_3d_layers=False)
        cands = decode_maps(views, DecodeConfig(**{**cfg.__dict__, "min_plane_deg": m}))
        if not cands:
            continue
        top = cands[0]
        row[f"err_{m:g}"] = geo.line_angle_deg(top.closing, g.closing)
        row[f"rule_{m:g}"] = "2views" if "2 views" in top.rules["closing"] else "1view"
        if m == MIN_PLANE_DEG[-1]:
            planes = [q.plane_n for q in top.peaks if q.plane_n is not None]
            row["plane_deg"] = _angle(planes[0], planes[1]) if len(planes) >= 2 else None
            n = top.peaks[0].normal
            row["approach_vs_normal_deg"] = None if n is None else _angle(g.approach, n)
    return [row]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    run = Path(args.run)
    dirs = sorted(p.parent for p in (run / "samples").glob("*/truth.json"))
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rows = [r for chunk in pool.map(rows_of, dirs, chunksize=4) for r in chunk]
    keys = sorted({k for r in rows for k in r})
    out = run / "roundtrip_v1" / "closing_diagnosis.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    for role, grp in group_by(rows, ("role",)).items():
        for subset, sel in (("all", grp), ("on1", [r for r in grp if r["views_on_target"] >= 1])):
            parts = []
            for m in MIN_PLANE_DEG:
                e = [r[f"err_{m:g}"] for r in sel if r.get(f"err_{m:g}") is not None]
                two = sum(r.get(f"rule_{m:g}") == "2views" for r in sel)
                parts.append(f"min_plane {m:g}: median {np.median(e):.2f} deg, 2-view {two}/{len(sel)}")
            print(f"{role[0]:14s} {subset:3s} n={len(sel):3d}  " + "; ".join(parts))
    print("wrote", out)


if __name__ == "__main__":
    main()
