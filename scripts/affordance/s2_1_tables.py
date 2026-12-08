"""S2-1 step 6 (CPU): the result tables, the shortcut check, the calibration and the Protocol O pass line from
`eval/*.csv`.

Writes `<out>/eval/tables.md` and `<out>/eval/summary.json`. Every number is a mean over the seeds (spread: the standard
deviation over seeds). Targets: only the demonstrated target (`source` demo, the one the instruction names) carries the
direction labels, so direction and approach errors and the hit rates are over those; the template targets enter the
position-only table and the multi-candidate recall.

  python scripts/affordance/s2_1_tables.py --config configs/affordance/s2_1_heads.yaml
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from affordance_vla.affordance.metrics import calibration
from affordance_vla.config import load_config

REPO = Path(__file__).resolve().parents[2]
HEADS = ("regression", "grid", "dense")
MAIN = {"frame": "far30", "split": "unseen_both"}
SPLITS = {
    "unseen kitchen + instance (main)": "unseen_both",
    "unseen kitchen": "unseen_kitchen",
    "unseen instance": "unseen_instance",
    "seen kitchen + instance, held-out samples": "seen",
}
PASS_POINTS = 0.10  # Protocol O: the dense head's 3 cm hit rate must beat each other head by this much


def group(kind: str) -> str:
    return "object" if kind.startswith("object:") else kind


def per_seed(df: pd.DataFrame, fn) -> dict:
    """fn(sub-frame) per seed -> (mean, std over seeds)."""
    vals = np.array([fn(d) for _, d in df.groupby("seed")], float)
    return {
        "mean": float(np.nanmean(vals)),
        "std": float(np.nanstd(vals)),
        "n": int(len(df) // max(1, df["seed"].nunique())),
    }


def hit(d: pd.DataFrame, t: float) -> float:
    ok = d["contact_m"].notna() & (d["contact_m"] <= t)
    return float(ok.mean()) if len(d) else float("nan")


def med(col: str, scale: float = 1.0):
    return lambda d: float(d[col].median() * scale) if d[col].notna().any() else float("nan")


def metric_rows(head_rows: dict[str, dict]) -> dict[str, tuple]:
    """name -> (function over a head's demo target rows)."""
    return {
        "hit@1cm": lambda d: hit(d, 0.01),
        "hit@2cm": lambda d: hit(d, 0.02),
        "hit@3cm": lambda d: hit(d, 0.03),
        "contact median (cm)": med("contact_m", 100),
        "pixel distance median (px)": med("pixel_px"),
        "closing line median (deg)": med("closing_deg"),
        "approach median (deg)": med("approach_deg"),
        "decoded": lambda d: float(d["decoded"].mean()),
    }


def fmt(m: dict, pct: bool = False, digits: int = 1) -> str:
    if m is None or not np.isfinite(m["mean"]):
        return "-"
    k = 100 if pct else 1
    return f"{m['mean'] * k:.{digits}f} ± {m['std'] * k:.{digits}f}"


def table(rows: list[list[str]], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(r) + " |" for r in rows]) + "\n"


def main_table(T: pd.DataFrame, F: pd.DataFrame, frame: str, split: str) -> tuple[str, dict]:
    tt = T[(T.frame == frame) & (T.split == split) & (T.source == "demo")]
    ff = F[(F.frame == frame) & (F.split == split)]
    names, pct = list(metric_rows({})), {"hit@1cm", "hit@2cm", "hit@3cm", "decoded"}
    res: dict[str, dict] = {}
    for h in HEADS:
        d, f = tt[tt["head"] == h], ff[ff["head"] == h]
        res[h] = {n: per_seed(d, fn) for n, fn in metric_rows({}).items()}
        res[h] |= {
            "named first": per_seed(f, lambda x: float(x["named_top"].mean())),
            "chance": per_seed(f, lambda x: float(x["chance_top"].mean())),
            "named found (3 cm)": per_seed(f, lambda x: float(x["named_found"].mean())),
            "named: selected output within 3 cm": per_seed(f, lambda x: float(x["named_top_hit"].mean())),
            "multi-candidate recall (3 cm)": per_seed(f, lambda x: float(x["recall"].mean())),
            "precision (3 cm)": per_seed(f, lambda x: float(x["precision"].mean())),
            "candidates per frame": per_seed(f, lambda x: float(x["n_candidates"].mean())),
            "two-view gap median (cm)": per_seed(d, med("view_gap_m", 100)),
        }
    keys = names + [
        "named first",
        "chance",
        "named found (3 cm)",
        "named: selected output within 3 cm",
        "multi-candidate recall (3 cm)",
        "precision (3 cm)",
        "candidates per frame",
        "two-view gap median (cm)",
    ]
    pct |= {
        "named first",
        "chance",
        "named found (3 cm)",
        "named: selected output within 3 cm",
        "multi-candidate recall (3 cm)",
        "precision (3 cm)",
    }
    rows = [[k] + [fmt(res[h][k], k in pct) for h in HEADS] for k in keys]
    n = {h: int((tt["head"] == h).sum() // max(1, tt[tt["head"] == h]["seed"].nunique())) for h in HEADS}
    return table(
        rows, ["metric (demonstrated target)", *HEADS]
    ) + f"\nframes: {int(len(ff) // max(1, ff['seed'].nunique()) // len(HEADS))}, targets per head: {n}\n", res


def by_kind(T: pd.DataFrame, frame: str, split: str) -> str:
    tt = T[(T.frame == frame) & (T.split == split) & (T.source == "demo")].copy()
    tt["group"] = tt["kind"].map(group)
    out = []
    for g, d in tt.groupby("group"):
        row = [g]
        for h in HEADS:
            x = d[d["head"] == h]
            row += [
                fmt(per_seed(x, lambda y: hit(y, 0.03)), True, 0),
                fmt(per_seed(x, med("closing_deg"))),
                fmt(per_seed(x, med("approach_deg"))),
            ]
        row.append(str(int(len(d) // len(HEADS) // max(1, d["seed"].nunique()))))
        out.append(row)
    head = ["part / object"] + [f"{h} {m}" for h in HEADS for m in ("hit@3cm %", "closing °", "approach °")] + ["n"]
    return table(out, head)


def by_object_category(T: pd.DataFrame, frame: str, split: str, top: int = 12) -> str:
    tt = T[(T.frame == frame) & (T.split == split) & (T.source == "demo") & T.kind.str.startswith("object:")]
    cats = tt.groupby("kind")["sample"].nunique().sort_values(ascending=False).head(top).index
    out = []
    for c in cats:
        d = tt[tt.kind == c]
        out.append(
            [c.removeprefix("object:")]
            + [fmt(per_seed(d[d["head"] == h], lambda y: hit(y, 0.03)), True, 0) for h in HEADS]
            + [str(int(len(d) // len(HEADS) // max(1, d["seed"].nunique())))]
        )
    return table(out, ["object category", *[f"{h} hit@3cm %" for h in HEADS], "n"])


def shortcut(T: pd.DataFrame, F: pd.DataFrame, frames_meta: pd.DataFrame, split: str) -> tuple[str, dict]:
    out, res = [], {}
    for fr in ("far30", "far15", "lead30"):
        dist = frames_meta[(frames_meta.frame == fr) & (frames_meta.split == split) & (frames_meta.part == "test")]
        row = [fr, f"{dist.gripper_dist_m.median() * 100:.0f}"]
        for h in HEADS:
            d = T[(T.frame == fr) & (T.split == split) & (T.source == "demo") & (T["head"] == h)]
            f = F[(F.frame == fr) & (F.split == split) & (F["head"] == h)]
            m = per_seed(d, lambda y: hit(y, 0.03))
            top = per_seed(f, lambda y: float(y["named_top"].mean()))
            res[(fr, h)] = (m["mean"], top["mean"])
            row += [fmt(m, True, 0), fmt(top, True, 0)]
        out.append(row)
    head = ["frame", "gripper-to-contact median (cm)"] + [
        f"{h} {m}" for h in HEADS for m in ("hit@3cm %", "named first %")
    ]
    return table(out, head), {f"{k[0]}/{k[1]}": v for k, v in res.items()}


def calibration_table(C: pd.DataFrame, T: pd.DataFrame, frame: str, split: str) -> str:
    out = []
    for h in HEADS:
        c = C[(C.frame == frame) & (C.split == split) & (C["head"] == h)]
        t = T[(T.frame == frame) & (T.split == split) & (T["head"] == h) & (T.source == "demo") & T.conf.notna()]
        a = calibration(c["conf"].to_numpy(), c["correct"].to_numpy())
        b = calibration(t["conf"].to_numpy(), (t["contact_m"] <= 0.03).astype(float).to_numpy())
        e = t[["conf", "contact_m"]].corr(method="spearman").iloc[0, 1]
        out.append(
            [
                h,
                str(a["n"]),
                f"{a['ece']:.3f}",
                f"{a['rank_corr']:.2f}",
                f"{a['mean_conf']:.2f}",
                f"{a['accuracy']:.2f}",
                f"{b['ece']:.3f}",
                f"{b['rank_corr']:.2f}",
                f"{e:.2f}",
            ]
        )
    return table(
        out,
        [
            "head",
            "candidates",
            "ECE",
            "rank corr (conf, hit)",
            "mean conf",
            "frac within 3 cm",
            "demo ECE",
            "demo rank corr",
            "Spearman(conf, error)",
        ],
    )


def pass_line(T: pd.DataFrame, F: pd.DataFrame, res: dict, seed: int = 20260108) -> dict:
    """Protocol O: dense hit@3 cm >= each other head + 10 points, and dense named-first >= each other head's."""
    tt = T[(T.frame == MAIN["frame"]) & (T.split == MAIN["split"]) & (T.source == "demo")]
    ff = F[(F.frame == MAIN["frame"]) & (F.split == MAIN["split"])]
    rng = np.random.default_rng(seed)
    per = {
        h: tt[tt["head"] == h].assign(h3=lambda d: (d.contact_m <= 0.03).astype(float)).groupby("sample").h3.mean()
        for h in HEADS
    }
    topf = {h: ff[ff["head"] == h].groupby("sample").named_top.mean() for h in HEADS}
    out = {}
    for other in ("regression", "grid"):
        gap = res["dense"]["hit@3cm"]["mean"] - res[other]["hit@3cm"]["mean"]
        s = per["dense"].index.intersection(per[other].index)
        boots = [(per["dense"][i].mean() - per[other][i].mean()) for i in (rng.choice(s, len(s)) for _ in range(2000))]
        tgap = res["dense"]["named first"]["mean"] - res[other]["named first"]["mean"]
        st = topf["dense"].index.intersection(topf[other].index)
        tb = [(topf["dense"][i].mean() - topf[other][i].mean()) for i in (rng.choice(st, len(st)) for _ in range(2000))]
        out[other] = {
            "hit3_gap_points": 100 * gap,
            "hit3_gap_ci95": [100 * np.percentile(boots, 2.5), 100 * np.percentile(boots, 97.5)],
            "named_first_gap_points": 100 * tgap,
            "named_first_gap_ci95": [100 * np.percentile(tb, 2.5), 100 * np.percentile(tb, 97.5)],
            "hit3_ok": bool(gap >= PASS_POINTS),
            "named_first_ok": bool(tgap >= 0),
        }
    out["passed"] = all(v["hit3_ok"] and v["named_first_ok"] for v in out.values() if isinstance(v, dict))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    root = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla")) / cfg["out"]
    ev = root / "eval"
    T, F, C = (pd.read_csv(ev / f"{n}_rows.csv") for n in ("target", "frame", "cand"))
    D = pd.read_csv(ev / "field_rows.csv")
    meta = pd.DataFrame(json.loads((root / "cache" / "frames.json").read_text()))
    md = ["# S2-1 map heads: results\n"]
    summary: dict = {}
    for title, split in SPLITS.items():
        frame = MAIN["frame"]
        sub = (T.part == "seen_test") if split == "seen" else (T.part == "test")
        sub_f = (F.part == "seen_test") if split == "seen" else (F.part == "test")
        text, res = main_table(T[sub], F[sub_f], frame, split)
        md += [f"## {title}, frame {frame}\n", text]
        summary[split] = {h: {k: v for k, v in r.items()} for h, r in res.items()}
        if split == MAIN["split"]:
            main_res = res
    md += [
        f"## Per part and object type: {MAIN['split']}, frame {MAIN['frame']}\n",
        by_kind(T[T.part == "test"], MAIN["frame"], MAIN["split"]),
        "\n## Per part and object type: unseen kitchen (any instance; the faucet has one instance, only here)\n",
        by_kind(T[T.part == "test"], MAIN["frame"], "unseen_kitchen"),
        "\n## Per object category (12 most frequent)\n",
        by_object_category(T[T.part == "test"], MAIN["frame"], MAIN["split"]),
    ]
    text, short = shortcut(T[T.part == "test"], F[F.part == "test"], meta, MAIN["split"])
    md += ["\n## Shortcut check: the same heads (trained on far30) on frames where the hand is nearer\n", text]
    md += [
        "\n## Confidence calibration (far30, unseen kitchen + instance)\n",
        calibration_table(C[C.part == "test"], T[T.part == "test"], MAIN["frame"], MAIN["split"]),
    ]
    d = D[(D.frame == MAIN["frame"]) & (D.split == MAIN["split"]) & (D.part == "test")]
    md += [
        "\n## Contact depth along the view ray, error at the demonstrated contact's cell (cm, median)\n",
        table(
            [[h, f"{d[d['head'] == h].cdepth_err_m.median() * 100:.1f}"] for h in ("grid", "dense")], ["head", "median"]
        ),
    ]
    pl = pass_line(T[T.part == "test"], F[F.part == "test"], main_res)
    md += ["\n## Protocol O pass line\n", "```json\n" + json.dumps(pl, indent=1) + "\n```\n"]
    summary |= {"pass_line": pl, "shortcut": short}
    (ev / "tables.md").write_text("\n".join(md))
    (ev / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
