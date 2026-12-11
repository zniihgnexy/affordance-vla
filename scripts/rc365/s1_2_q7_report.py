"""AFFO-53 Q7, stage 4 (CPU, numpy): gain, cosine, blank-image result and the control difference of every checkpoint.

Reads the snapshots (stage 2) and `pred_<run>_<step>.npz` (stage 3); writes under `report.out`: `q7_summary.json`
(every number with bootstrap intervals, episodes resampled whole), `q7_tables.md`, `q7_per_snapshot.csv`, and the branch
of each run by the thresholds of the config (fixed before any number existed).

  /data/xinyizheng/envs/starvla/bin/python scripts/rc365/s1_2_q7_report.py --config configs/s1_2/q7.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from affordance_vla.analysis.q7_gain import (  # noqa: E402
    BLANK_DEMO,
    DEMO,
    REAL,
    branch,
    by_task,
    effects,
    fit_and_shift,
    gain_summary,
)
from affordance_vla.config import load_config, resolved  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))


def ci(block: dict, digits: int = 2) -> str:
    return f"{block['value']:.{digits}f} [{block['low']:.{digits}f}, {block['high']:.{digits}f}]"


def table_row(name: str, step: int, summary: dict) -> str:
    g, fit = summary["gain"], summary["fit"]
    norm = summary["emb_over_queries"]
    return (f"| {name} | {step} | {summary['n']} | {ci(g['real']['gamma'])} | {ci(g['real']['cosine'])} | "
            f"{ci(g['control']['gamma'])} | {ci(g['real_vs_control']['gamma_minus_control'])} | "
            f"{ci(g['blank_real']['gamma'])} | {ci(g['blank_real']['cosine'])} | "
            f"{summary['emb_abs']:.1f} | {'-' if np.isnan(norm) else f'{norm:.3f}'} | {fit['demo_mae']:.3f} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    r, snapdir = cfg["report"], W / cfg["snapshots"]["out"]
    snap = dict(np.load(snapdir / "snapshots.npz"))
    meta = json.loads((snapdir / "snapshots_meta.json").read_text())["snapshots"]
    episodes = [f"{m['task']}/{m['episode']}" for m in meta]
    tasks = [m["task"] for m in meta]
    summary: dict = {"n_snapshots": len(meta), "checkpoints": {}, "branch": {}}
    rows, per_snapshot = [], []
    for path in sorted((W / cfg["infer"]["out"]).glob("pred_*.npz")):
        run, step = path.stem[len("pred_"):].rsplit("_", 1)
        data = np.load(path)
        pred = data["pred"]
        emb, queries = data["emb_norm"][:, DEMO], data["query_norm"][:, DEMO]
        entry = {"n": len(pred), "mode": str(data["mode"]), "seconds": float(data["seconds"]),
                 "load_seconds": float(data["load_seconds"]),
                 "gain": gain_summary(pred, snap["label_change"], snap["mask"], episodes, r["n_boot"], r["seed"]),
                 "fit": fit_and_shift(pred, snap["chunk"], snap["mask"]),
                 "tasks": by_task(pred, snap["label_change"], snap["mask"], tasks),
                 "emb_abs": float(np.nanmean(emb)) if np.isfinite(emb).any() else float("nan"),
                 "emb_over_queries": float(np.nanmean(emb / np.maximum(queries - emb, 1e-9)))
                 if np.isfinite(queries).any() else float("nan")}
        near = np.array([m["distance_m"] < r["near_m"] for m in meta])
        entry["by_distance"] = {
            name: {"n": int(sel.sum()), **{k: v for k, v in gain_summary(
                pred[sel], snap["label_change"][sel], snap["mask"][sel], list(np.array(episodes)[sel]),
                r["n_boot"], r["seed"])["real"].items() if k in ("gamma", "cosine")}}
            for name, sel in (("near", near), ("far", ~near)) if sel.sum() >= 5}
        entry["tasks"] = {t: {k: v for k, v in x.items()} for t, x in entry["tasks"].items()}
        summary["checkpoints"][f"{run}_{step}"] = entry
        rows.append((run, int(step), entry))
        real = effects(pred, snap["label_change"], snap["mask"], DEMO, REAL, 0)
        blank = effects(pred, snap["label_change"], snap["mask"], BLANK_DEMO, BLANK_DEMO + 2, 0)
        per_snapshot += [{"run": run, "step": int(step), "task": tasks[i], "episode": meta[i]["episode"],
                          "t": meta[i]["step"], "alternate": meta[i]["alternate"], "distance_m": meta[i]["distance_m"],
                          "gamma": real[i].gamma, "cosine": real[i].cosine, "signed": real[i].signed,
                          "gamma_blank": blank[i].gamma} for i in range(len(pred))]
    for run in sorted({name for name, _, _ in rows}):
        by_step = {step: e["gain"]["real"]["gamma"]["value"] for name, step, e in rows if name == run}
        last = max(by_step)
        first = min(by_step)
        summary["branch"][run] = {
            "gamma_last": by_step[last], "step_last": last, "step_first": first, "gamma_first": by_step[first],
            "branch": branch(by_step[last], by_step[first] if first != last else None, r["high"], r["low"],
                             r["flat_rise"])}
    summary["config"] = resolved(cfg, args.config, args.set, REPO)["_source"]
    out = W / r["out"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "q7_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    with (out / "q7_per_snapshot.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_snapshot[0]))
        writer.writeheader()
        writer.writerows(per_snapshot)
    legend = ("gamma = share of the label change realised (pooled over snapshots); cosine = direction; control = the "
              "same edit in a random direction, same size; blank = images replaced by grey, plan kept; emb norm = "
              "mean norm of the plan embedding (route A); emb/q = that over the norm of the action-token states it "
              "is added to (measured for R2-12k only); MAE = mean absolute error of the demonstrated-plan output "
              "against the demonstrated chunk. Intervals: 95 %, episodes resampled.\n\n")
    text = [f"# Q7: open-loop gain on {len(meta)} snapshots of {len(set(episodes))} demonstration episodes\n\n",
            legend,
            "| run | step | N | gamma real | cosine real | gamma control | real - control | gamma blank | cosine blank "
            "| emb norm | emb/q | MAE |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"]
    text += [table_row(run, step, e) + "\n" for run, step, e in sorted(rows)]
    text += ["\n## Branch (thresholds fixed in advance: high >= %.1f, low < %.1f, flat = rise < %.1f from the first "
             "to the last step)\n\n" % (r["high"], r["low"], r["flat_rise"])]
    text += [f"- {run}: gamma {b['gamma_first']:.2f} at {b['step_first']} -> {b['gamma_last']:.2f} at "
             f"{b['step_last']}: **{b['branch']}**\n" for run, b in summary["branch"].items()]
    text += ["\n## Per task, pooled gamma of the real edit / of the control (last checkpoint of each run)\n\n"]
    for run, step, e in rows:
        if step == summary["branch"][run]["step_last"]:
            text.append(f"- {run} {step}: " + "; ".join(
                f"{t} {x['real']['gamma']:.2f} / {x['control']['gamma']:.2f} (n={x['real']['n']})"
                for t, x in e["tasks"].items()) + "\n")
    text += [f"\n## Split by the distance of the other target (near < {r['near_m']:.2f} m), last checkpoint\n\n"]
    for run, step, e in rows:
        if step == summary["branch"][run]["step_last"]:
            text.append(f"- {run} {step}: " + "; ".join(
                f"{k} n={v['n']} gamma {ci(v['gamma'])} cosine {ci(v['cosine'])}" for k, v in e["by_distance"].items())
                + "\n")
    (out / "q7_tables.md").write_text("".join(text))
    print("".join(text))


if __name__ == "__main__":
    main()
