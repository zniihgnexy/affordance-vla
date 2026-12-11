"""S4-1: the `demo` and `template` label sources are bit-for-bit unchanged (server, CPU only).

Regenerates two demonstrations with the original `scripts/affordance/gen_labels.py` of this branch into a new folder
and compares every file with the S1-1 run `runs/affordance_module/s1_1_labels_v3` made before AFFO-63 (arrays equal,
json equal, png bytes equal). The category code lives in separate files and changes none of the existing ones;
this check is the proof on the outputs.

  source envs/server/robocasa365_env.sh; export PYTHONPATH=$PWD
  "$RC365_PYTHON" scripts/affordance/s4_1_check_unchanged.py [--samples pretrain_OpenDrawer_0001 ...]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"
REFERENCE = "runs/affordance_module/s1_1_labels_v3"
SAMPLES = ("pretrain_OpenDrawer_0001", "pretrain_PickPlaceCounterToCabinet_0000")


def same(a: Path, b: Path) -> bool:
    if a.suffix == ".npz":
        za, zb = np.load(a, allow_pickle=True), np.load(b, allow_pickle=True)
        return set(za.files) == set(zb.files) and all(np.array_equal(za[k], zb[k]) for k in za.files)
    if a.suffix == ".json":
        return json.loads(a.read_text()) == json.loads(b.read_text())
    return a.read_bytes() == b.read_bytes()


def compare(ref: Path, new: Path) -> dict:
    files = sorted(p.relative_to(ref) for p in ref.rglob("*") if p.is_file())
    bad = [str(f) for f in files if not (new / f).exists() or not same(ref / f, new / f)]
    made = (p.relative_to(new) for p in new.rglob("*") if p.is_file())
    extra = sorted(str(f) for f in made if not (ref / f).exists())
    return {"files": len(files), "different": bad, "extra": extra}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--samples", nargs="*", default=list(SAMPLES))
    ap.add_argument("--out", default="runs/rc365_category/s4_1_v1/unchanged_check")
    args = ap.parse_args()
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    out = work / args.out
    gen = REPO / "scripts/affordance/gen_labels.py"
    config = REPO / "configs/affordance/s1_1_labels_v3.yaml"
    cmd = [sys.executable, str(gen), "--config", str(config), "--set", f"out={args.out}", "--set", "workers=2"]
    cmd += ["--only", *args.samples]
    subprocess.run(cmd, check=True, cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)})
    res = {s: compare(work / REFERENCE / "samples" / s, out / "samples" / s) for s in args.samples}
    res["identical"] = all(not r["different"] and not r["extra"] for r in res.values())
    (out / "unchanged_check.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    sys.exit(0 if res["identical"] else 1)


if __name__ == "__main__":
    main()
