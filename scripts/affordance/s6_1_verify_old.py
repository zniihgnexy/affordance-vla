"""S6-1 step 8: the old files are as they were (the acceptance check "old truth and old results unchanged").

Checks, from files only:
 1. every old truth file hashes to the value in the old manifest, and `s5_bench.verify_manifest` of the old root and of the v2 root
    return no mismatch (the frame files are the old ones, the v2 truth files are the ones its manifest lists);
 2. the v2 truth files of the frames that were not changed are byte-identical to the old ones;
 3. no file under the old result folders (benchmark, S5-1, S5-2, S5-3, S5-4) is newer than the start of S6-1 (`--since`, a local
    time stamp such as "2026-12-14 23:00"; the first S6-1 file on the NAS is `s6_1_v1/geom/M_seen_000.npz`).

  python scripts/affordance/s6_1_verify_old.py --run $W/runs/rc365_category/s6_1_v1 --bench $W/runs/rc365_category/s5_bench_v1
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from affordance_vla.affordance.s5_bench import sha256, verify_manifest


def newer_than(root: Path, stamp: float) -> list[str]:
    return sorted(str(p) for p in root.rglob("*") if p.is_file() and not p.is_symlink() and p.stat().st_mtime > stamp)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--since", help="local time of the start of S6-1, 'YYYY-MM-DD HH:MM'; default: the mtime of s6_1_v1/geom/M_seen_000.npz")
    args = ap.parse_args()
    run, bench = Path(args.run), Path(args.bench)
    stamp = time.mktime(time.strptime(args.since, "%Y-%m-%d %H:%M")) if args.since else (run / "geom/M_seen_000.npz").stat().st_mtime
    old = json.loads((bench / "manifest.json").read_text())
    new = json.loads((run / "benchmark_truth_v2/manifest.json").read_text())
    bad_truth = [f["truth_file"] for f in old["frames"] if sha256(bench / f["truth_file"]) != f["truth_file_sha256"]]
    unchanged_differs = [f["name"] for f in new["frames"] if not f["truth_changed"] and sha256(bench / f["truth_file"]) != sha256(run / "benchmark_truth_v2" / f["truth_file"])]
    cat = bench.parent
    folders = [bench, cat / "s5_1_v1", cat / "s5_2_reg_v1", cat / "s5_3_point_v1", cat / "s5_4_v1"]
    touched = {str(d): newer_than(d, stamp) for d in folders}
    result = {
        "old_truth_files": len(old["frames"]), "old_truth_hash_mismatch": bad_truth,
        "old_manifest_verify": verify_manifest(bench), "v2_manifest_verify": verify_manifest(run / "benchmark_truth_v2"),
        "unchanged_frames_not_byte_identical": unchanged_differs,
        "v2_truth_files_changed": sum(f["truth_changed"] for f in new["frames"]),
        "files_newer_than_start": {k: len(v) for k, v in touched.items()}, "first_newer_files": {k: v[:3] for k, v in touched.items() if v},
        "since": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stamp)),
    }
    (run / "old_files_check.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "first_newer_files"}, indent=1))
    ok = not (bad_truth or result["old_manifest_verify"] or result["v2_manifest_verify"] or unchanged_differs or any(touched.values()))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
