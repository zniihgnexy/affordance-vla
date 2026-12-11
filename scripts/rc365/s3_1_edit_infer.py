"""AFFO-59 S3-1, single-field edits, stage 2 (GPU; submit through the shared queue): the policy's raw action chunks on
every snapshot under the demonstrated plan and under each single-field edit (real and random-axis controls).

Variants per snapshot: `demo`, then `<field>_real`, `<field>_ctrl0`, `<field>_ctrl1` for every field of the config. The
loading and batching are those of `s1_2_q7_infer.py`. Output `<out>/pred_<run>_<step>.npz` (`pred` (N, V, 16, 12)
normalised chunks, `variants`); a checkpoint whose file exists is skipped.

  bash scripts/server/submit_queue_job.sh 164 s3_1_edit_infer 40000 1 "cards=0 1 2 3 5" -- \
      bash $PWD/scripts/rc365/run_s3_1_edit_infer_gpu.sh
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s1_2_q7_infer import checkpoint_path, load_policy, run_variant  # noqa: E402

from affordance_vla.config import git_commit, load_config  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))


def variant_names(fields: list[str], controls: int) -> list[str]:
    kinds = ["real"] + [f"ctrl{k}" for k in range(controls)]
    return ["demo"] + [f"{field}_{kind}" for field in fields for kind in kinds]


def examples_for(snap: dict, meta: list[dict], fields: list[str], variant: str) -> list[dict]:
    """Examples of one variant: demonstrated plan, or the plan of edit `<field>_<real|ctrlK>` (route F, `plan`)."""
    if variant == "demo":
        plans = snap["plan_demo"]
    else:
        field, kind = variant.rsplit("_", 1)
        plans = snap["plan"][:, fields.index(field), 0 if kind == "real" else 1 + int(kind[4:])]
    return [{"image": list(snap["images"][i]), "lang": row["lang"], "plan": plans[i].astype(np.float32)}
            for i, row in enumerate(meta)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    c, e = cfg["infer"], cfg["edits"]
    out = W / c["out"]
    out.mkdir(parents=True, exist_ok=True)
    snapdir = W / e["out"]
    snap = dict(np.load(snapdir / "snapshots.npz"))
    meta = json.loads((snapdir / "snapshots_meta.json").read_text())["snapshots"]
    names = variant_names(e["fields"], e["controls"])
    (out / "infer_config_resolved.json").write_text(json.dumps(
        {**cfg, "_source": {"config": args.config, "overrides": args.set, "commit": git_commit(REPO)},
         "n_snapshots": len(meta), "variants": names}, indent=1))
    started = time.time()
    for run, step in c["checkpoints"]:
        target = out / f"pred_{run}_{step}.npz"
        if target.exists():
            continue
        if (time.time() - started) / 60 > c["budget_minutes"]:
            print(f"BUDGET: stop before {run} {step}", flush=True)
            break
        began = time.time()
        model, spy = load_policy(checkpoint_path(c, run, step))
        results = [run_variant(model, spy, examples_for(snap, meta, e["fields"], v), c["batch_size"])[0] for v in names]
        np.savez_compressed(target, pred=np.stack(results, axis=1), variants=np.array(names), mode=c["modes"][run],
                            seconds=time.time() - began, ckpt=str(checkpoint_path(c, run, step)))
        print(f"{run} {step}: {time.time() - began:.0f}s, {len(meta)} snapshots x {len(names)} variants", flush=True)
        del model
        import torch
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
