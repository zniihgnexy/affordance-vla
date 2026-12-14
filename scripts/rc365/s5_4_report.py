"""The S5-4 tables from the episode records (AFFO-73): `summary.json` and `table.md`.

Reads `<s5_1 eval>/<group>/episodes.jsonl` (AFFO-66's C0, I-GT, K-GT, K-Pred: not rerun) and `<s5_4 eval>/K-Pred-Reg/episodes.jsonl`, and
computes issue section 3 with `affordance_vla/analysis/s5_4_stats.py` (which applies `s5_1_stats.py`'s rules to the new group; standard
library only, so the numbers can be recomputed with plain Python). No GPU, no simulator:
  python scripts/rc365/s5_4_report.py [--out <folder>]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from affordance_vla.analysis import s5_1_stats as st  # noqa: E402
from affordance_vla.analysis import s5_4_stats as st4  # noqa: E402

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
EVAL_S5_1 = W / "runs/rc365_category/s5_1_v1/eval"
EVAL_S5_4 = W / "runs/rc365_category/s5_4_v1/eval"
CELLS = st4.CELLS


def load_rows(old: Path, new: Path) -> list[dict]:
    rows = []
    for root, groups in ((old, st.GROUPS), (new, (st4.NEW,))):
        for group in groups:
            path = root / group / "episodes.jsonl"
            if path.exists():
                rows += [{**json.loads(line), "group": group} for line in path.read_text().splitlines() if line.strip()]
    return rows


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:+.1f}"


def ci(c: list[float] | None) -> str:
    return "n/a" if c is None else f"[{pct(c[0])}, {pct(c[1])}]"


def med(x: dict, key: str = "median", digits: int = 1) -> str:
    return f"{x[key]:.{digits}f}" if x.get("n") else "-"


def markdown(s: dict) -> str:
    out = ["## Success (wins/episodes)", "", "| group | " + " | ".join(CELLS) + " |", "|---|" + "---|" * len(CELLS)]
    for g in st4.GROUPS:
        out.append(f"| {g} | " + " | ".join(f"{s['rates'][g][c]['wins']}/{s['rates'][g][c]['n']}" if s["rates"][g][c]["n"] else "-" for c in CELLS) + " |")
    out += ["", "## Retained gain (K-Pred-x - C0) / (K-GT - C0), bootstrap 95 % interval (line: >= 0.5)", "",
            "| cell | head | K-x - C0 | K-GT - C0 | retained | interval | resamples with K-GT - C0 > 0 |", "|---|---|---|---|---|---|---|"]
    for c in CELLS:
        for g in (st4.OLD, st4.NEW):
            r = s["retained"][c][g]
            if not r.get("pairs"):
                continue
            value = "undefined (K-GT - C0 <= 0)" if r["retained"] is None else f"{r['retained']:.2f}"
            out.append(f"| {c} | {g} | {pct(r['pred_minus_ref'])} | {pct(r['gt_minus_ref'])} | {value} | {r['ci95'] and [round(v, 2) for v in r['ci95']]} | {r['ci_share_of_resamples']:.0%} |")
    out += ["", "## Paired differences (points, bootstrap 95 % interval)", "", "| cell | pair | pairs | difference | interval | a only | b only |", "|---|---|---|---|---|---|---|"]
    for c in CELLS:
        for name, d in s["paired"][c].items():
            if d.get("pairs"):
                out.append(f"| {c} | {name} | {d['pairs']} | {pct(d['difference'])} | {ci(d['ci95'])} | {d['a_only']} | {d['b_only']} |")
    out += ["", "## Pick at the episode start (record contact to the true handle point)", "",
            "| group | cell | n | " + " | ".join(st.PICKS) + " | frame mismatch |", "|---|---|---|" + "---|" * (len(st.PICKS) + 1)]
    for g in (st4.OLD, st4.NEW):
        for c in CELLS:
            k = s["groups"][g][c]["pick"]
            if k["n"]:
                out.append(f"| {g} | {c} | {k['n']} | " + " | ".join(str(k[x]) for x in st.PICKS) + f" | {k['frame_mismatch']} |")
    out += ["", "## Errors (medians; contact in cm, directions in degrees)", "",
            "| group | cell | record contact | first event | approach | within 20 | closing | within 20 |", "|---|---|---|---|---|---|---|---|"]
    for g in st4.GROUPS:
        for c in CELLS:
            e = s["groups"][g][c]["errors"]
            if e["first_event_cm"]["n"] or e["record_contact_cm"]["n"]:
                w = lambda k: "-" if e[k].get("within_20") is None else f"{e[k]['within_20']:.0%}"  # noqa: E731
                out.append(f"| {g} | {c} | {med(e['record_contact_cm'])} (n={e['record_contact_cm']['n']}) | {med(e['first_event_cm'])} (n={e['first_event_cm']['n']}) | "
                           f"{med(e['approach_deg'])} | {w('approach_deg')} | {med(e['closing_deg'])} | {w('closing_deg')} |")
    out += ["", "## Failure attribution (episodes per class; standard v1 section 2 G)", "", "| group | cell | " + " | ".join(st.CLASSES) + " |", "|---|---|" + "---|" * len(st.CLASSES)]
    for g in st4.GROUPS:
        for c in CELLS:
            a = s["groups"][g][c]["attribution"]
            if a["n"]:
                out.append(f"| {g} | {c} | " + " | ".join(str(a["classes"][k]) for k in st.CLASSES) + " |")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-s5-1", type=Path, default=EVAL_S5_1)
    parser.add_argument("--eval-s5-4", type=Path, default=EVAL_S5_4)
    parser.add_argument("--out", type=Path, default=EVAL_S5_4)
    args = parser.parse_args()
    summary = st4.summary(load_rows(args.eval_s5_1, args.eval_s5_4))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "table.md").write_text(markdown(summary) + "\n")
    print(markdown(summary))


if __name__ == "__main__":
    main()
