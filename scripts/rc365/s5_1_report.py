"""The S5-1 tables from the episode records (AFFO-66): `summary.json` and `table.md` next to the evaluation folders.

Reads `<eval>/<group>/episodes.jsonl` for the groups that exist (C0, I-GT, K-GT, K-Pred) and computes section 6 of the issue with
affordance_vla/analysis/s5_1_stats.py (standard library only; the rules are in its docstring). Needs no GPU, no simulator:
  python scripts/rc365/s5_1_report.py --eval $W/runs/rc365_category/s5_1_v1/eval [--out <folder>]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from affordance_vla.analysis import s5_1_stats as st  # noqa: E402

CELLS = (st.SEEN_CELL, st.MAIN_CELL, "D_seen")
S4_0_BASE = {"M_seen": (34, 60), "M_tall_thin": (17, 60), "D_seen": (41, 60)}  # the S4-0 base policy, cited, not rerun


def load_rows(eval_dir: Path) -> list[dict]:
    rows = []
    for group in st.GROUPS:
        path = eval_dir / group / "episodes.jsonl"
        if path.exists():
            rows += [{**json.loads(line), "group": group} for line in path.read_text().splitlines() if line.strip()]
    return rows


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:+.1f}"


def ci(c: list[float] | None) -> str:
    return "n/a" if c is None else f"[{pct(c[0])}, {pct(c[1])}]"


def markdown(s: dict) -> str:
    out = ["## Success (wins/episodes) per cell and group", "", "| group | " + " | ".join(CELLS) + " |", "|---|" + "---|" * len(CELLS)]
    out.append("| S4-0 base (cited) | " + " | ".join(f"{S4_0_BASE[c][0]}/{S4_0_BASE[c][1]}" for c in CELLS) + " |")
    for g in st.GROUPS:
        cells = [s["rates"][g][c] for c in CELLS]
        out.append(f"| {g} | " + " | ".join(f"{x['wins']}/{x['n']}" if x["n"] else "-" for x in cells) + " |")
    out += ["", "## Paired differences (points, bootstrap 95 % interval)", "", "| cell | pair | pairs | difference | interval |", "|---|---|---|---|---|"]
    for c in CELLS:
        for name, d in s["paired"][c].items():
            if d.get("pairs"):
                out.append(f"| {c} | {name} | {d['pairs']} | {pct(d['difference'])} | {ci(d['ci95'])} |")
    p = s["pass_lines"]
    l1, l2, l3 = p["line1_k_gt_minus_c0"], p["line2_k_gt_minus_i_gt"], p["line3_retained_main"]
    out += ["", "## Pass lines", ""]
    out.append(f"1. `M_tall_thin` K-GT - C0: {pct(l1.get('difference'))} points {ci(l1.get('ci95'))}; line >= +10 and interval excludes 0: **{l1['passes']}**")
    for name in ("line1_gap_k_gt", "line1_gap_c0"):
        g = p[name]
        out.append(f"   - seen - tall_thin gap ({name[-4:]}): {pct(g.get('gap'))} {ci(g.get('ci95'))}")
    gd = p["line1_gap_difference"]
    out.append(f"   - gap(K-GT) - gap(C0): {pct(gd.get('gap_difference'))} {ci(gd.get('ci95'))}")
    out.append(f"2. `M_tall_thin` K-GT - I-GT: {pct(l2.get('difference'))} points {ci(l2.get('ci95'))}; interval excludes 0 above: **{l2['passes']}**")
    retained = "undefined (K-GT - C0 <= 0)" if l3.get("retained") is None else f"{l3['retained']:.2f}"
    out.append(f"3. retained gain (K-Pred - C0)/(K-GT - C0) on `M_tall_thin`: {retained}, interval {l3.get('ci95')} "
               f"({l3.get('ci_share_of_resamples', 0):.0%} of resamples had K-GT - C0 > 0); line >= 0.5: **{l3['passes']}**")
    out += ["", "## Failure attribution (episodes per class)", "", "| group | cell | " + " | ".join(st.CLASSES) + " |", "|---|---|" + "---|" * len(st.CLASSES)]
    for g in st.GROUPS:
        for c in CELLS:
            a = s["attribution"][g][c]
            if a["n"]:
                out.append(f"| {g} | {c} | " + " | ".join(str(a["classes"][k]) for k in st.CLASSES) + " |")
    out += ["", "## K-Pred pick (record contact to the true point)", "", "| cell | n | " + " | ".join(st.PICKS) + " | frame mismatch |", "|---|---|" + "---|" * (len(st.PICKS) + 1)]
    for c in CELLS:
        k = s["k_pred_pick"][c]
        if k["n"]:
            out.append(f"| {c} | {k['n']} | " + " | ".join(str(k[x]) for x in st.PICKS) + f" | {k['frame_mismatch']} |")
    out.append(f"\nS3-2's reference: {st.S3_2_HITS[0]}/{st.S3_2_HITS[1]} hits.")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval", type=Path, required=True, help="folder holding <group>/episodes.jsonl")
    parser.add_argument("--out", type=Path, help="where summary.json and table.md go (default: --eval)")
    args = parser.parse_args()
    summary = st.summary(load_rows(args.eval), CELLS)
    out = args.out or args.eval
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "table.md").write_text(markdown(summary) + "\n")
    print(markdown(summary))


if __name__ == "__main__":
    main()
