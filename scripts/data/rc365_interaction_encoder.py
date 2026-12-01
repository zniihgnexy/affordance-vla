"""A2 of AFFO-32: a small point-set encoder of the interaction sphere, trained contrastively on pretrain events, and
checks 1-3 repeated on its embeddings. CPU only; training sees pretrain events only.

  /data/xinyizheng/envs/starvla/bin/python scripts/data/rc365_interaction_encoder.py \\
      --config configs/rc365_interaction/encoder.yaml [--set epochs=20]

Check 1 cannot retrain an encoder per kitchen, so the pretrain kitchens are dealt into `folds` groups: for each group
an encoder is trained on the other groups and the group's events are retrieved from the others. Checks 2 and 3 train
on all pretrain events and use the target events as queries.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from affordance_vla.analysis import interaction_checks as chk
from affordance_vla.analysis import interaction_encoder as enc
from affordance_vla.analysis import interaction_plots as plots
from affordance_vla.analysis import interaction_run as run
from affordance_vla.analysis import interaction_table as tab
from affordance_vla.analysis.interaction_report import predict_table, retrieval_table
from affordance_vla.config import load_config, resolved

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"
FAMILIES = {"objects": "object", "parts": "part"}


class Inputs:
    """Point sets, side vectors, labels and groups of the events of a store, for one radius."""

    def __init__(self, store: tab.Store, radius: float, side_blocks: list[str]):
        self.store, self.radius, self.side_blocks = store, radius, side_blocks
        types = sorted(set(store.data["action"]))
        self.labels = np.array([types.index(a) for a in store.data["action"]])
        pair = [f"{k}|{i}" for k, i in zip(store.data["kitchen"], store.data["instance"])]
        self.groups = np.array([sorted(set(pair)).index(p) for p in pair])
        self.tag = f"r{int(round(radius * 100)):02d}"

    def points(self, k: int) -> np.ndarray:
        return self.store.point_sets(self.radius, k)

    def side(self, k: int) -> np.ndarray | None:
        if not self.side_blocks:
            return None
        return np.concatenate([self.store.data[f"{b}_{self.tag}_{k}"] for b in self.side_blocks], axis=1)

    def samples(self, rows: np.ndarray, moments: list[int]):
        points = np.concatenate([self.points(k)[rows] for k in moments])
        side = None if not self.side_blocks else np.concatenate([self.side(k)[rows] for k in moments])
        reps = len(moments)
        return points, side, np.tile(self.labels[rows], reps), np.tile(self.groups[rows], reps)

    def embed(self, model, k: int) -> np.ndarray:
        return enc.embed(model, self.points(k), self.side(k))


def train(inputs: Inputs, rows: np.ndarray, moments: list[int], cfg: dict, seed: int):
    points, side, labels, groups = inputs.samples(rows, moments)
    tc = enc.TrainConfig(cfg["epochs"], cfg["batch"], cfg["lr"], temperature=cfg["temperature"], seed=seed)
    return enc.train_encoder(points, labels, groups, tc, side)


def kitchen_folds(kitchens: np.ndarray, folds: int) -> np.ndarray:
    names = sorted(set(kitchens))
    order = np.random.default_rng(0).permutation(len(names))
    fold_of = {names[i]: j % folds for j, i in enumerate(order)}
    return np.array([fold_of[k] for k in kitchens])


def check1_folds(inputs: Inputs, store: tab.Store, pre: np.ndarray, cfg: dict) -> dict:
    """Grouped-fold retrieval over pretrain events: one encoder per fold, scored per family."""
    table = store.table(inputs.radius, 2)
    rows = np.flatnonzero(pre)
    fold = kitchen_folds(store.data["kitchen"][rows], cfg["folds"])
    queries, hits, ratios = [], [], []
    for f in range(cfg["folds"]):
        model = train(inputs, rows[fold != f], cfg["moments"], cfg, cfg["seeds"][0])
        emb = inputs.embed(model, 2)
        gal, qry = rows[fold != f], rows[fold == f]
        g, q = chk.assemble(["emb"], {"emb": emb[gal]}, {"emb": emb[qry]})
        queries.append(qry)
        hits.append(gal[chk.nearest(g, q)])
        sub = replace(table.rows(qry), blocks={"emb": emb[qry]})
        if len(set(sub.action)) > 1:
            ratios.append(chk.class_ratio(sub, ["emb"])["ratio"])
    queries, hits = np.concatenate(queries), np.concatenate(hits)
    out = {}
    for fam, kind in cfg.get("families", FAMILIES).items():
        pick = store.data["kind"][queries] == kind
        fam_table_q = table.rows(queries[pick])
        result = run.with_interval(chk.summarise_retrieval(fam_table_q, table, hits[pick]))
        result["class_ratio_mean_over_folds"] = float(np.mean(ratios)) if ratios else None
        out[fam] = result
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config if not Path(args.config).is_absolute() else args.config, args.set)
    torch.set_num_threads(cfg["threads"])
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    out = work / cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    store = tab.load_store(work / cfg["check"] / "store.npz")
    chosen = json.loads((work / cfg["check"] / "results.json").read_text())["radius"]["chosen"]
    radius = cfg["radius"] or int(chosen[1:]) / 100
    pre, tgt = store.data["split"] == "pretrain", store.data["split"] == "target"
    kind = store.data["kind"]
    families = cfg.get("families", FAMILIES)
    results = {"radius": radius, "variants": {}}
    markdown = [f"Encoder checks, radius {radius} m (chosen by check.yaml: {chosen})", ""]
    for variant, side_blocks in cfg["variants"].items():
        inputs = Inputs(store, radius, side_blocks)
        res = {"check1": check1_folds(inputs, store, pre, cfg), "seeds": {}}
        for seed in cfg["seeds"]:
            model = train(inputs, np.flatnonzero(pre), cfg["moments"], cfg, seed)
            emb = {k: inputs.embed(model, k) for k in range(5)}
            has_instance = (
                store.data["instance"] != ""
            )  # an object grasp is "seen" by its instance, a part by its kitchen
            seen = np.where(
                has_instance,
                np.isin(store.data["instance"], store.data["instance"][pre]),
                np.isin(store.data["kitchen"], store.data["kitchen"][pre]),
            )
            if seed == cfg["seeds"][0]:
                np.savez_compressed(out / f"embeddings_{variant}.npz", **{f"m{k}": v for k, v in emb.items()})
                xy = plots.pca_2d(emb[2], pre)
                plots.embedding_figure(
                    out / f"embedding_{variant}.png",
                    xy,
                    store.data["action"],
                    store.data["split"],
                    f"Embedding of the sphere at t0 ({variant}, r={radius * 100:.0f} cm, seed {seed})",
                    seen,
                )
            res["seeds"][str(seed)] = {"check2": {}, "check3": {}}
            for fam, fk in families.items():
                mask = kind == fk
                base = store.table(radius, 2, mask)
                table = replace(base, blocks={"emb": emb[2][mask]})
                res["seeds"][str(seed)]["check2"][fam] = run.check_transfer(
                    table.rows(pre[mask]), table.rows(tgt[mask]), {"emb": ["emb"]}
                )
                for k in cfg["approach_moments"]:
                    blocks = {"emb": emb[k][mask], "plan_app": store.data[f"plan_app_{k}"][mask]}
                    t3 = replace(store.table(radius, k, mask, s5="back"), blocks=blocks)
                    d = store.data
                    targets = {
                        f"{key}_{part}": d[f"target_{key}_{k}"][mask & sel]
                        for key in ("closing", "motion")
                        for part, sel in (("train", pre), ("test", tgt))
                    }
                    res["seeds"][str(seed)]["check3"][f"{fam}_m{k}"] = run.check_predict(
                        t3.rows(pre[mask]),
                        t3.rows(tgt[mask]),
                        {"emb": ["emb"], "emb_plan_app": ["emb", "plan_app"]},
                        targets,
                        cfg["methods"],
                    )
        results["variants"][variant] = res
        first = str(cfg["seeds"][0])
        for fam in families:
            markdown += [
                f"### Encoder {variant}, check 1 (grouped folds), {fam}",
                "",
                retrieval_table({"sets": {variant: res["check1"][fam]}}),
                "",
            ]
            markdown += [
                f"### Encoder {variant}, check 2, {fam}, seed {first}",
                "",
                retrieval_table(res["seeds"][first]["check2"][fam]),
                "",
            ]
            for k in cfg["approach_moments"]:
                markdown += [
                    f"### Encoder {variant}, check 3, {fam}, moment {k}, seed {first}",
                    "",
                    predict_table(res["seeds"][first]["check3"][f"{fam}_m{k}"]),
                    "",
                ]
    (out / "results.json").write_text(
        json.dumps({**results, "_source": resolved(cfg, args.config, args.set, REPO)}, indent=1)
    )
    (out / "results.md").write_text("\n".join(markdown))
    print(out / "results.md")


if __name__ == "__main__":
    main()
