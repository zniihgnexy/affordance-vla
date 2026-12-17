"""S6-1 step 3 (numpy only): the benchmark truth v2 for the mug frames whose old truth point is not on the handle.

Rule (written before any score is computed; the numbers it uses come from the geometry audit alone):
  - a frame is a PROBLEM frame when its old truth point is more than `--flag-cm` (default 1.0 cm) from the nearest handle point
    of the mug (`s6_handle`); only problem frames get a new truth, every other truth file is copied byte for byte;
  - a new truth is the label read on the handle points only, with the category frame turned to the measured handle azimuth
    (`s6_truth.handle_target`), written in the same file layout as the old one;
  - frames between `--accept-cm` (0.5 cm) and `--flag-cm` keep the old truth and are listed as exceptions (the contact is at the
    root of the handle).
Old files are not touched: the new truth lives in `<run>/benchmark_truth_v2/` (`truth/`, `manifest.json`, `frames` -> the old
frames), and `old_sha256.json` records the hash of every old truth file before and after.

  python scripts/affordance/s6_1_new_truth.py --run $W/runs/rc365_category/s6_1_v1 --bench $W/runs/rc365_category/s5_bench_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from affordance_vla.affordance import category as cat
from affordance_vla.affordance.s6_audit import audit_point, load, mug_fit
from affordance_vla.affordance.s6_truth import geometry, handle_target, old_truth_point, rotated_target
from affordance_vla.config import load_config

REPO = Path(__file__).resolve().parents[2]
ANGLE_FIELDS = ("closing", "approach", "path")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def line_deg(a, b) -> float:
    c = abs(float(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b)))
    return float(np.degrees(np.arccos(np.clip(c, 0, 1))))


def vec_deg(a, b) -> float:
    c = float(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def frame_report(model, tree, name: str, g: dict, args) -> tuple[dict, dict | None]:
    """(report row, new truth record dict or None for an unchanged frame)."""
    geom, fit = geometry(g), mug_fit(g)
    old_point = old_truth_point(model, geom)
    row = {
        "cell": str(g["cell"]),
        "index": int(g["index"]),
        "rebuild_vs_file_m": float(np.linalg.norm(old_point - g["gt_contact_base_frame_file"])),
        "old": audit_point(g, fit, old_point),
    }
    to_handle = row["old"]["to_handle_cm"]
    row["status"] = "problem" if to_handle > args.flag_cm else "ok"
    if row["status"] == "ok":
        row["exception"] = "at the root of the handle" if to_handle > args.accept_cm else None
        return row, None
    t, peak_all, peak_handle = handle_target(model, geom, fit, tree)
    b = t.in_base(geom)
    row["new"] = audit_point(g, fit, b["point"])
    row["new"] |= {"peak_score": t.score, "field_peak_all": peak_all, "field_peak_on_handle": peak_handle}
    rot = rotated_target(model, geom, fit, tree)
    row["rotate_only"] = audit_point(g, fit, rot.in_base(geom)["point"])
    ob = model.target(geom).in_base(geom)
    row["moved_cm"] = 100.0 * float(np.linalg.norm(b["point"] - ob["point"]))
    row["closing_change_deg"] = line_deg(b["closing"], ob["closing"])
    row["approach_change_deg"] = vec_deg(b["approach"], ob["approach"])
    row["exception"] = None if row["new"]["to_handle_cm"] <= args.accept_cm else "new point farther than --accept-cm"
    return row, cat.to_record(model, t, geom, "object:mug", None, {"truth_version": 2}).to_dict()


def write_truth(old_file: Path, new_file: Path, record: dict | None, row: dict) -> None:
    if record is None:
        shutil.copyfile(old_file, new_file)
        return
    body = json.loads(old_file.read_text())
    old_meta = body["truth_record"]["meta"]
    record["meta"] = {**old_meta, **{k: v for k, v in record["meta"].items() if k in ("peak_score", "region_points", "region_radius_m", "centre_base_m", "path_base", "motion_base")}}
    record["meta"]["truth_version"] = 2
    record["meta"]["s6_1"] = {
        "rule": "label read on the handle points only, frame turned to the measured handle azimuth (AFFO-82)",
        "old_point_base": body["truth_record"]["grasps"][0]["point"],
        "old_to_handle_cm": row["old"]["to_handle_cm"],
        "new_to_handle_cm": row["new"]["to_handle_cm"],
    }
    body["truth_record"] = record
    new_file.write_text(json.dumps(body, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--bench", required=True, help="the old benchmark root (s5_bench_v1)")
    ap.add_argument("--config", default="configs/affordance/s5_bench.yaml")
    ap.add_argument("--flag-cm", type=float, default=1.0)
    ap.add_argument("--accept-cm", type=float, default=0.5)
    args = ap.parse_args()
    run, bench = Path(args.run), Path(args.bench)
    cfg = load_config(REPO / args.config)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    model = cat.load_model(work / cfg["models"]["mug_handle"])
    tree = cKDTree(model.field.points)
    out = run / "benchmark_truth_v2"
    (out / "truth").mkdir(parents=True, exist_ok=True)
    if not (out / "frames").exists():
        (out / "frames").symlink_to(bench / "frames")
    old_manifest = json.loads((bench / "manifest.json").read_text())
    rows, hashes = {}, {}
    for f in sorted((run / "geom").glob("*.npz")):
        rows[f.stem], record = frame_report(model, tree, f.stem, load(f), args)
        old_file = bench / "truth" / f"{f.stem}.json"
        write_truth(old_file, out / "truth" / f"{f.stem}.json", record, rows[f.stem])
    frames = []
    for e in old_manifest["frames"]:
        old_file, new_file = bench / e["truth_file"], out / e["truth_file"]
        if not new_file.exists():  # the drawer-handle cell: unchanged, copied
            shutil.copyfile(old_file, new_file)
        hashes[e["name"]] = {"old": sha256(old_file), "recorded_in_old_manifest": e["truth_file_sha256"], "new": sha256(new_file)}
        frames.append({**e, "truth_file_sha256": hashes[e["name"]]["new"], "old_truth_file_sha256": e["truth_file_sha256"],
                       "truth_changed": hashes[e["name"]]["new"] != e["truth_file_sha256"]})
    manifest = {**old_manifest, "name": "s5_bench_v1_truth_v2", "based_on": old_manifest["name"], "frames": frames,
                "note": "truth files of the mug cells with the old truth off the handle replaced (AFFO-82); frames/ links to the old frames"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (run / "old_sha256.json").write_text(json.dumps(hashes, indent=1))
    (run / "new_truth_report.json").write_text(json.dumps({"flag_cm": args.flag_cm, "accept_cm": args.accept_cm, "frames": rows}, indent=1))
    probs = [k for k, r in rows.items() if r["status"] == "problem"]
    worst = max(r["rebuild_vs_file_m"] for r in rows.values())
    print(f"{len(rows)} mug frames, {len(probs)} problem frames, worst rebuild-vs-file {worst:.2e} m ->", out)


if __name__ == "__main__":
    main()
