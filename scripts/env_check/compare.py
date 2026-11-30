"""Compare two folders written by capture.py: every .npz array and every other file, byte for byte (AFFO-33).

  python scripts/env_check/compare.py OLD_DIR NEW_DIR [--ignore-key KEY ...] [--json out.json]
.json files are compared as byte strings, or, with --ignore-key, as data without those keys.
Prints one line per array: `identical`, or the largest absolute difference and how many elements differ.
Exit status 0 only if every file and array is identical.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def compare_arrays(a: np.ndarray, b: np.ndarray) -> dict:
    if a.shape != b.shape or a.dtype != b.dtype:
        return {"identical": False, "note": f"shape/dtype {a.shape} {a.dtype} vs {b.shape} {b.dtype}"}
    if a.dtype.kind in "OUS":
        return {"identical": bool(np.array_equal(a, b))}
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return {"identical": bool(np.array_equal(a, b, equal_nan=a.dtype.kind == "f")),
            "max_abs_diff": float(np.nanmax(diff)) if diff.size else 0.0, "n_different": int((diff > 0).sum()),
            "n": int(diff.size)}


def _without(value, keys: set):
    """A JSON value with the named keys removed at any depth (timings, output paths)."""
    if isinstance(value, dict):
        return {k: _without(v, keys) for k, v in value.items() if k not in keys}
    if isinstance(value, list):
        return [_without(v, keys) for v in value]
    return value


def same_json(a: Path, b: Path, ignore: set) -> bool:
    return _without(json.loads(a.read_text()), ignore) == _without(json.loads(b.read_text()), ignore)


def compare_dirs(old: Path, new: Path, ignore: set = frozenset()) -> dict:
    report = {}
    for path in sorted(p for p in old.rglob("*") if p.is_file()):
        rel = str(path.relative_to(old))
        other = new / rel
        if not other.exists():
            report[rel] = {"identical": False, "note": "missing in new"}
        elif path.suffix == ".npz":
            with np.load(path, allow_pickle=False) as x, np.load(other, allow_pickle=False) as y:
                keys = sorted(set(x.files) | set(y.files))
                report[rel] = {k: compare_arrays(x[k], y[k]) if k in x.files and k in y.files
                               else {"identical": False, "note": "key missing"} for k in keys}
        elif path.suffix == ".json" and ignore:
            report[rel] = {"identical": same_json(path, other, set(ignore))}
        else:
            same = hashlib.sha256(path.read_bytes()).digest() == hashlib.sha256(other.read_bytes()).digest()
            report[rel] = {"identical": same}
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("old", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--ignore-key", nargs="*", default=[], help="JSON keys left out (e.g. seconds)")
    args = ap.parse_args()
    report = compare_dirs(args.old, args.new, set(args.ignore_key))
    bad = 0
    for rel, entry in report.items():
        items = entry.items() if "identical" not in entry else [("", entry)]
        for key, res in items:
            ok = res["identical"]
            bad += not ok
            extra = "" if ok else "  " + ", ".join(f"{k}={v}" for k, v in res.items() if k != "identical")
            print(f"{'identical' if ok else 'DIFFERENT':9s} {rel} {key}{extra}")
    print(f"{bad} differing item(s)")
    if args.json:
        args.json.write_text(json.dumps(report, indent=1))
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
