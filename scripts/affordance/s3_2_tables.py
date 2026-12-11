"""S3-2 step 3 (CPU): the residual-depth head against S2-1's dense head, and the confidence calibration.

Reads the evaluation CSVs of three runs (`scripts/affordance/s2_1_eval.py`, same frames, same decoder): `new` = the
residual-depth head (`s3_2_heads_v1`), `s2_1` = S2-1's dense head as delivered (its decode used the labels' per-cell
depth), `s2_1_sensor` = the same S2-1 head decoded on the sensor's per-cell depth, which is all the new head can use.
Frames: the main test set (unseen kitchen + instance, far30) and the two extra ones (far15, lead30). Calibration: the
reliability curve of the candidates' confidence against "within 3 cm of a true target", ECE, and (optional) temperature
scaling fitted on the VALIDATION frames only, then applied to the test frames. Writes `<new run>/eval/s3_2_tables.md`
and `s3_2_summary.json`.

  python scripts/affordance/s3_2_tables.py --config configs/affordance/s3_2_heads.yaml
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from s2_1_tables import fmt, hit, med, per_seed, table

from affordance_vla.affordance.metrics import calibration
from affordance_vla.config import load_config

REPO = Path(__file__).resolve().parents[2]
MAIN_SPLIT = "unseen_both"
FRAMES = ("far30", "far15", "lead30")
ORACLE_DEPTH_3CM = (
    0.469  # S2-1 acceptance: the dense head with the true contact depth swapped in (affo54_accept/oracle_depth/)
)
TEMPS = np.exp(np.linspace(np.log(0.2), np.log(20), 200))


def load(root: Path) -> dict[str, pd.DataFrame]:
    ev = root / "eval"
    rows = {n: pd.read_csv(ev / f"{n}_rows.csv") for n in ("target", "frame", "cand", "field")}
    return {n: r[r["head"] == "dense"] for n, r in rows.items()}  # S2-1's CSVs hold all three heads


def head_row(d: dict[str, pd.DataFrame], frame: str, split: str = MAIN_SPLIT) -> dict:
    sel = lambda x: x[(x.frame == frame) & (x.split == split) & (x.part == "test")]  # noqa: E731
    t, f, c = sel(d["target"]), sel(d["frame"]), sel(d["field"])
    t = t[t.source == "demo"]
    return {
        "3 cm hit (%)": fmt(per_seed(t, lambda x: hit(x, 0.03)), True),
        "1 cm / 2 cm hit (%)": f"{fmt(per_seed(t, lambda x: hit(x, 0.01)), True, 1).split(' ')[0]} / "
        f"{fmt(per_seed(t, lambda x: hit(x, 0.02)), True, 1).split(' ')[0]}",
        "contact error median (cm)": fmt(per_seed(t, med("contact_m", 100))),
        "contact depth error at the contact cell, median (cm)": fmt(per_seed(c, med("cdepth_err_m", 100))),
        "named target ranked first (%)": fmt(per_seed(f, lambda x: float(x["named_top"].mean())), True),
        "closing line median (deg)": fmt(per_seed(t, med("closing_deg"))),
        "approach median (deg)": fmt(per_seed(t, med("approach_deg"))),
        "frames": str(int(len(f) // max(1, f["seed"].nunique()))),
    }


def comparison(runs: dict[str, dict[str, pd.DataFrame]], frame: str) -> str:
    rows = {name: head_row(d, frame) for name, d in runs.items()}
    keys = list(next(iter(rows.values())))
    return table([[k] + [rows[n][k] for n in rows] for k in keys], ["metric (demonstrated target)", *rows])


def fit_temperature(conf: np.ndarray, correct: np.ndarray) -> float:
    """The T of p' = sigmoid(logit(p) / T) with the lowest log loss on (conf, correct)."""
    z = np.log(np.clip(conf, 1e-6, 1 - 1e-6) / (1 - np.clip(conf, 1e-6, 1 - 1e-6)))
    y = correct.astype(float)

    def nll(t: float) -> float:
        p = np.clip(1 / (1 + np.exp(-z / t)), 1e-9, 1 - 1e-9)
        return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())

    return float(min(TEMPS, key=nll))


def apply_temperature(conf: np.ndarray, t: float) -> np.ndarray:
    c = np.clip(conf, 1e-6, 1 - 1e-6)
    return 1 / (1 + np.exp(-np.log(c / (1 - c)) / t))


def reliability(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> list[dict]:
    which = np.clip(np.digitize(conf, np.linspace(0, 1, bins + 1)[1:-1]), 0, bins - 1)
    return [
        {
            "bin": b,
            "n": int((which == b).sum()),
            "mean_conf": float(conf[which == b].mean()),
            "hit_rate": float(correct[which == b].mean()),
        }
        for b in range(bins)
        if (which == b).any()
    ]


def calibration_block(cand: pd.DataFrame, frame: str = "far30") -> dict:
    """Per seed: ECE of the test candidates before and after a temperature fitted on that seed's validation frames."""
    out: dict = {"seeds": []}
    pooled_c, pooled_y, pooled_t = [], [], []
    for seed, test in cand[(cand.part == "test") & (cand.split == MAIN_SPLIT) & (cand.frame == frame)].groupby("seed"):
        val = cand[(cand.part == "val") & (cand.seed == seed) & (cand.frame == frame)]
        t = fit_temperature(val.conf.to_numpy(), val.correct.to_numpy())
        c, y = test.conf.to_numpy(), test.correct.to_numpy()
        before, after = calibration(c, y), calibration(apply_temperature(c, t), y)
        out["seeds"].append(
            {
                "seed": int(seed),
                "temperature": t,
                "n_val": int(len(val)),
                "n_test": int(len(test)),
                "ece_before": before["ece"],
                "ece_after": after["ece"],
                "mean_conf": before["mean_conf"],
                "hit_rate": before["accuracy"],
                "rank_corr": before["rank_corr"],
            }
        )
        pooled_c.append(c), pooled_y.append(y), pooled_t.append(apply_temperature(c, t))
    c, y, ct = (np.concatenate(x) for x in (pooled_c, pooled_y, pooled_t))
    out["reliability_before"], out["reliability_after"] = reliability(c, y), reliability(ct, y)
    return out


def calibration_table(block: dict, s2_1_ece: dict[str, float]) -> str:
    rows = [
        [
            str(s["seed"]),
            f"{s['n_test']}",
            f"{s['mean_conf']:.2f}",
            f"{s['hit_rate']:.2f}",
            f"{s['rank_corr']:.2f}",
            f"{s['ece_before']:.3f}",
            f"{s['temperature']:.2f}",
            f"{s['ece_after']:.3f}",
        ]
        for s in block["seeds"]
    ]
    rows += [["S2-1 dense (3-seed mean)", "", "", "", "", f"{s2_1_ece['dense']:.3f}", "", ""]]
    return table(
        rows,
        [
            "seed",
            "test candidates",
            "mean conf",
            "share within 3 cm",
            "rank corr",
            "ECE",
            "T (fitted on val)",
            "ECE after T",
        ],
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    work = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
    new_root = work / cfg["out"]
    runs = {
        "s2_1 dense (as delivered)": load(work / cfg["reference"]),
        "s2_1 dense, sensor depth": load(new_root / "ref_s2_1_sensor_decode"),
        "S3-2 residual dense": load(new_root),
    }
    md = ["# S3-2: residual-depth dense head\n"]
    summary: dict = {"oracle_depth_3cm_reference": ORACLE_DEPTH_3CM}
    for frame in FRAMES:
        md += [f"## {frame}, unseen kitchen + instance (mean ± std over 3 seeds)\n", comparison(runs, frame)]
        summary[frame] = {n: head_row(d, frame) for n, d in runs.items()}
    md.append(
        f"True contact depth swapped in (S2-1 acceptance): 3 cm hit {100 * ORACLE_DEPTH_3CM:.1f} % (far30, main).\n"
    )
    block = calibration_block(runs["S3-2 residual dense"]["cand"])
    ece_old = calibration(
        *(lambda c: (c.conf.to_numpy(), c.correct.to_numpy()))(
            runs["s2_1 dense (as delivered)"]["cand"].query(
                "part == 'test' and split == @MAIN_SPLIT and frame == 'far30'"
            )
        )
    )
    md += [
        "## Confidence calibration, far30, unseen kitchen + instance (candidates)\n",
        calibration_table(block, {"dense": ece_old["ece"]}),
        "\nReliability (pooled over seeds), before: `" + json.dumps(block["reliability_before"]) + "`\n",
        "\nafter the temperature: `" + json.dumps(block["reliability_after"]) + "`\n",
    ]
    summary["calibration"] = block | {"s2_1_dense_ece_pooled": ece_old["ece"]}
    (new_root / "eval").mkdir(exist_ok=True)
    (new_root / "eval" / "s3_2_tables.md").write_text("\n".join(md))
    (new_root / "eval" / "s3_2_summary.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
