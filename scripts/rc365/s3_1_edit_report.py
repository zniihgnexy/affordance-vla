"""AFFO-59 S3-1, single-field edits, stage 3 (CPU, numpy): gamma, cosine and intervals of each field's edit.

Per field (approach, closing, motion): over the snapshots on which the edit is defined, the effect of the real edit on
the policy's chunk against the expected change (`affordance_vla.analysis.edit_effect`), the same for the random-axis
controls, and real minus control, with 95 % intervals from resampling whole episodes. The reading ("heard", "weak",
"not heard") uses the thresholds of the config, fixed before the numbers. Writes `<report.out>/edit_summary.json` and
`edit_tables.md`.

  /data/xinyizheng/envs/starvla/bin/python scripts/rc365/s3_1_edit_report.py --config configs/rc365/s3_1/edits.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from affordance_vla.analysis.edit_effect import bootstrap, edit_effect  # noqa: E402
from affordance_vla.config import load_config, resolved  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))


def reading(block: dict, heard: float, weak: float) -> str:
    """The pre-registered reading of one field from its real-edit gamma and cosine intervals."""
    gamma, cosine = block["gamma"]["value"], block["cosine"]
    if not np.isfinite(gamma) or not np.isfinite(cosine["low"]):
        return "undefined"
    if cosine["low"] > 0 and gamma >= heard:
        return "heard"
    return "not heard" if cosine["low"] <= 0 or gamma < weak else "weak"


def field_summary(pred: np.ndarray, snap: dict, names: list[str], field_index: int, field: str, groups: list,
                  controls: int, n_boot: int, seed: int) -> dict:
    """Effects of the real edit and of the controls of one field on the snapshots where it is defined."""
    ok = np.flatnonzero(snap["valid"][:, field_index])
    index = {name: i for i, name in enumerate(names)}

    def effects(kind: int) -> list:
        column = index[f"{field}_{'real' if kind == 0 else f'ctrl{kind - 1}'}"]
        return [edit_effect(pred[i, 0], pred[i, column], label_change=snap["label_change"][i, field_index, kind],
                            mask=snap["mask"][i, field_index, kind]) for i in ok]

    real = effects(0)
    ctrl = [e for kind in range(1, controls + 1) for e in effects(kind)]
    episodes = [groups[i] for i in ok]
    summary = bootstrap(real * controls, episodes * controls, n_boot, seed, controls=ctrl)
    summary["real"] = bootstrap(real, episodes, n_boot, seed)
    summary["control"] = bootstrap(ctrl, episodes * controls, n_boot, seed)
    summary["n_snapshots"], summary["n_episodes"] = len(ok), len(set(episodes))
    tasks = [groups[i].split("/")[0] for i in ok]
    summary["tasks"] = {t: tasks.count(t) for t in sorted(set(tasks))}
    return summary


def interval(block: dict, digits: int = 2) -> str:
    return f"{block['value']:.{digits}f} [{block['low']:.{digits}f}, {block['high']:.{digits}f}]"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    e, i, r = cfg["edits"], cfg["infer"], cfg["report"]
    snapdir = W / e["out"]
    snap = dict(np.load(snapdir / "snapshots.npz"))
    meta = json.loads((snapdir / "snapshots_meta.json").read_text())["snapshots"]
    groups = [f"{m['task']}/{m['episode']}" for m in meta]
    summary: dict = {"n_snapshots": len(meta), "checkpoints": {}}
    lines = [f"# Single-field plan edits on {len(meta)} snapshots ({len(set(groups))} target-split episodes)\n\n",
             "gamma = share of the expected change realised (pooled over snapshots), cosine = its direction; "
             "control = the same field turned by the same angle about a random axis; 95 % intervals, episodes "
             "resampled.\n\n",
             "| checkpoint | field | N snapshots / episodes | gamma real | cosine real | gamma control "
             "| cosine control "
             "| gamma real - control | reading |\n| --- | --- | --- | --- | --- | --- | --- | --- | --- |\n"]
    for path in sorted((W / i["out"]).glob("pred_*.npz")):
        data = np.load(path)
        pred, names = data["pred"], [str(v) for v in data["variants"]]
        entry = {}
        for k, field in enumerate(e["fields"]):
            s = field_summary(pred, snap, names, k, field, groups, e["controls"], r["n_boot"], r["seed"])
            s["reading"] = reading(s["real"], r["heard"], r["weak"])
            entry[field] = s
            real, control = s["real"], s["control"]
            lines.append(f"| {path.stem[5:]} | {field} | {s['n_snapshots']} / {s['n_episodes']} "
                         f"| {interval(real['gamma'])} | {interval(real['cosine'])} | {interval(control['gamma'])} "
                         f"| {interval(control['cosine'])} | {interval(s['gamma_minus_control'])} | {s['reading']} |\n")
        summary["checkpoints"][path.stem[5:]] = entry
    summary["config"] = resolved(cfg, args.config, args.set, REPO)["_source"]
    out = W / r["out"]
    out.mkdir(parents=True, exist_ok=True)
    (out / "edit_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    (out / "edit_tables.md").write_text("".join(lines))
    print("".join(lines))


if __name__ == "__main__":
    main()
