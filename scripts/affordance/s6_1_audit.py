"""S6-1 step 2 (numpy only): measure the old truth point of every mug frame of the S5 benchmark against the handle.

Reads the geometry files of `s6_1_dump_geometry.py`; writes `<run>/audit/audit_old_truth.json` and `.csv` with, per frame:
the distance from the old truth point to the nearest handle point (cm) and to the body circle (cm, positive outside), the
azimuth of the point, the azimuth of the handle found without the old frame (`s6_handle.fit_mug`), their difference, and
how far the old frame's x axis is from the handle (the frame is fitted by `category_frame.fit_frame`). One command:

  python scripts/affordance/s6_1_audit.py --run $W/runs/rc365_category/s6_1_v1
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from affordance_vla.affordance.s6_audit import audit_point, load, mug_fit


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="the S6-1 run directory (has geom/)")
    ap.add_argument("--out", help="default: <run>/audit")
    args = ap.parse_args()
    run = Path(args.run)
    out = Path(args.out) if args.out else run / "audit"
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    for f in sorted((run / "geom").glob("*.npz")):
        g = load(f)
        row = audit_point(g, mug_fit(g), g["gt_contact_base_frame_file"])
        rows[f.stem] = {"cell": str(g["cell"]), "index": int(g["index"]), "instance": str(g["model_name"]), **row}
    (out / "audit_old_truth.json").write_text(json.dumps(rows, indent=1))
    keys = list(next(iter(rows.values())))
    with open(out / "audit_old_truth.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", *keys])
        for name, r in rows.items():
            w.writerow([name, *[(f"{r[k]:.3f}" if isinstance(r[k], float) else r[k]) for k in keys]])
    print(len(rows), "frames ->", out)


if __name__ == "__main__":
    main()
