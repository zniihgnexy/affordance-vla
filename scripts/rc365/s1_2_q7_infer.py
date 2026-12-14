"""AFFO-53 Q7, stage 3 (GPU; submit through the shared queue): the policy's raw action chunks on every snapshot variant.

For each checkpoint (a merged AFFO-20 run, see `configs/s1_2/q7.yaml`), in the priority order of the config and while
the time budget lasts, the policy is run on every snapshot under these plan variants (route A: the plan vector of the
example; route D: the plan drawn on the two agent-view images):

  demo        the demonstrated plan                 real     the plan at the real alternative target
  ctrl0/1     the plan moved by the same size in a random direction
  noplan      the all-zero plan (what unlabelled samples get)
  blank_*     the same plans with all three images replaced by one flat grey picture
For route A it also records the norm of the plan embedding and of the action-token states it is added to.
Output: `<out>/pred_<run>_<step>.npz` (`pred` (N, V, 16, 12) normalised chunks, `variants`, norms, seconds). Nothing
else is written; a checkpoint whose file exists is skipped, so a restarted job continues.

  bash scripts/server/submit_queue_job.sh 164 s1_2_q7 40000 1 "cards=0 1 2 3 5" -- \
      bash $PWD/scripts/rc365/run_s1_2_q7_gpu.sh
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
from affordance_vla.config import git_commit, load_config  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
VARIANTS = ("demo", "real", "ctrl0", "ctrl1", "noplan", "blank_demo", "blank_real", "blank_ctrl0")
PLAN_OF = {"demo": None, "real": 0, "ctrl0": 1, "ctrl1": 2, "noplan": "none", "blank_demo": None, "blank_real": 0,
           "blank_ctrl0": 1}


def checkpoint_path(c: dict, run: str, step: int) -> Path:
    # AFFO-55: `merged_all` puts every checkpoint, 12000 included, in merged_root (S2-2 has no 12000)
    folder = (W / c["runs_root"] / f"{run}_merged_{step}" if step == 12000 and not c.get("merged_all")
              else W / c["merged_root"] / f"{run}_merged_{step}")
    return folder / "checkpoints" / f"steps_{step}_pytorch_model.pt"


def plans_of(snap: dict, variant: str, i: int) -> np.ndarray:
    key = PLAN_OF[variant]
    if key is None:
        return snap["plan_demo"][i]
    if key == "none":
        return np.zeros_like(snap["plan_demo"][i])
    return snap["plan"][i, key]


def build_examples(snap: dict, meta: list[dict], variant: str, mode: str, c: dict, cameras: dict) -> list[dict]:
    from PIL import Image

    from affordance_vla.sim.rc365_plan_draw import draw_plan_on_views
    from affordance_vla.training.rc365_plan_hooks import CAMERA_KEYS

    examples = []
    for i, row in enumerate(meta):
        images = snap["images"][i]
        if variant.startswith("blank"):
            images = np.full_like(images, c["blank_value"])
        plan = plans_of(snap, variant, i).astype(np.float32)
        if mode in ("A", "F"):  # F: AFFO-55, FiLM, the same vector
            examples.append({"image": list(images), "lang": row["lang"], "plan": plan})
        elif mode == "M":  # AFFO-55: the plan as Gaussian maps on the visual-token grid
            from affordance_vla.plan.rc365_plan_map import plan_map_grids

            examples.append({"image": list(images), "lang": row["lang"],
                             "plan_map": plan_map_grids(plan, snap["gripper"][i], cameras)})
        else:
            views = [Image.fromarray(im) for im in images]
            if plan.any():
                views = draw_plan_on_views(views, CAMERA_KEYS, plan, snap["gripper"][i], cameras)
            examples.append({"image": [np.asarray(v) for v in views], "lang": row["lang"]})
    return examples


def load_policy(ckpt: Path):
    import torch
    from starVLA.model.framework.base_framework import baseframework
    from train_plan_launcher import patch_plan

    from affordance_vla.heads.rc365_plan_interface import PlanInterface

    patch_plan(loader_hook=False)
    model = baseframework.from_pretrained(str(ckpt)).to(torch.bfloat16).to("cuda").eval()
    spy = {"emb": None, "queries": None}
    if isinstance(getattr(model, "plan_interface", None), PlanInterface):  # route A only
        model.plan_interface.register_forward_hook(lambda _m, _i, out: spy.__setitem__("emb", out.detach().float()))
        cls, gather = type(model), type(model)._gather_action_token_embeddings

        def gather_spy(self, *a, **k):
            queries = gather(self, *a, **k)
            spy["queries"] = queries.detach().float()
            return queries
        if not getattr(cls, "_q7_spy", False):
            cls._gather_action_token_embeddings, cls._q7_spy = gather_spy, True
    return model, spy


def run_variant(model, spy, examples: list[dict], batch: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    preds, emb, queries = [], [], []
    for start in range(0, len(examples), batch):
        out = model.predict_action(examples=examples[start:start + batch], do_sample=False)
        preds.append(np.asarray(out["normalized_actions"], dtype=np.float32))
        n = len(preds[-1])
        emb.append(np.full(n, np.nan) if spy["emb"] is None
                   else spy["emb"].norm(dim=-1).reshape(n, -1).mean(1).cpu().numpy())
        queries.append(np.full(n, np.nan) if spy["queries"] is None
                       else spy["queries"].norm(dim=-1).mean(1).cpu().numpy())
    return np.concatenate(preds), np.concatenate(emb), np.concatenate(queries)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    c = cfg["infer"]
    out = W / c["out"]
    out.mkdir(parents=True, exist_ok=True)
    snapdir = W / cfg["snapshots"]["out"]
    snap = dict(np.load(snapdir / "snapshots.npz"))
    meta = json.loads((snapdir / "snapshots_meta.json").read_text())["snapshots"]
    from affordance_vla.sim.rc365_plan_draw import load_cameras

    cameras, started, last, done = load_cameras(), time.time(), 0.0, []
    (out / "infer_config_resolved.json").write_text(json.dumps(
        {**cfg, "_source": {"config": args.config, "overrides": args.set, "commit": git_commit(REPO)},
         "n_snapshots": len(meta), "variants": VARIANTS}, indent=1))
    for run, step in c["checkpoints"]:
        target = out / f"pred_{run}_{step}.npz"
        if target.exists():
            continue
        elapsed = (time.time() - started) / 60
        if elapsed + 1.1 * last / 60 > c["budget_minutes"]:
            print(f"BUDGET: {elapsed:.1f} min used, the next checkpoint needs about {last / 60:.1f}: stop before "
                  f"{run} {step}", flush=True)
            break
        began = time.time()
        mode = c["modes"][run]
        model, spy = load_policy(checkpoint_path(c, run, step))
        loaded = time.time() - began
        results = [run_variant(model, spy, build_examples(snap, meta, v, mode, c, cameras), c["batch_size"])
                   for v in VARIANTS]
        np.savez_compressed(target, pred=np.stack([r[0] for r in results], axis=1), variants=np.array(VARIANTS),
                            emb_norm=np.stack([r[1] for r in results], axis=1),
                            query_norm=np.stack([r[2] for r in results], axis=1), mode=mode,
                            load_seconds=loaded, seconds=time.time() - began, ckpt=str(checkpoint_path(c, run, step)))
        last = time.time() - began
        done.append([run, step, round(last)])
        print(f"{run} {step}: {last:.0f}s (load {loaded:.0f}s), {len(meta)} snapshots x {len(VARIANTS)} variants",
              flush=True)
        del model
        import torch
        torch.cuda.empty_cache()
    print(f"done {done}; total {(time.time() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
