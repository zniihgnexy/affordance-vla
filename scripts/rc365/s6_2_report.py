"""S6-2 report (AFFO-83): the numbers of `affordance_vla/analysis/s6_2_stats.py` from the saved episode records, as summary.json and table.md.

Reads K-GT's rows from AFFO-66's evaluation (not rerun) and the rows of K-GT-Dwrong / K-GT-Dnone from this issue's, audits the plan vectors
the policy was given in every recorded episode (`replay/<cell>/<task>_<index>/episode.json`), and writes both next to the new groups' folders.
Standard library only (CPU, seconds):
  python scripts/rc365/s6_2_report.py [--old $W/runs/rc365_category/s5_1_v1/eval] [--new $W/runs/rc365_category/s6_2_v1/eval]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from affordance_vla.analysis import s6_2_stats as s6  # noqa: E402

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
EDIT_OF = {"K-GT-Dwrong": "wrong", "K-GT-Dnone": "none"}


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def audit_group(folder: Path, group: str) -> dict:
    """`audit_queries` over every recorded episode of `group`; `all_ok` needs every episode ok and at least one."""
    per_episode, ok_all = {}, True
    for episode in sorted(folder.glob("replay/*/*/episode.json")):
        info = json.loads(episode.read_text())
        result = s6.audit_queries(info["plan_queries"], EDIT_OF[group])
        per_episode[f"{episode.parent.parent.name}/{episode.parent.name}"] = {k: result[k] for k in ("queries", "edited", "ok")} | {
            "approach_deg_min_max": [min(result["approach_deg"]), max(result["approach_deg"])] if result["approach_deg"] else None,
            "closing_deg_min_max": [min(result["closing_deg"]), max(result["closing_deg"])] if result["closing_deg"] else None,
            "outside_max_abs": result["outside_max_abs"]}
        ok_all = ok_all and result["ok"]
    return {"episodes": len(per_episode), "all_ok": ok_all and bool(per_episode), "per_episode": per_episode}


def table(summary: dict) -> str:
    def line(g, c):
        r, e = summary["rates"][g][c], summary["groups"][g][c]["errors"]
        med = lambda k: e[k].get("median")  # noqa: E731
        fmt = lambda v: "-" if v is None else f"{v:.1f}"  # noqa: E731
        near = e["first_event_within_5cm"]
        return f"| {g} | {c} | {r['wins']}/{r['n']} | {fmt(med('closing_deg'))} | {fmt(med('approach_deg'))} | {near['count']}/{near['of']} |"

    rows = ["| group | cell | success | closing err median (deg) | approach err median (deg) | first event <= 5 cm |", "|---|---|---|---|---|---|"]
    rows += [line(g, c) for g in (s6.REF, *s6.GROUPS) for c in s6.CELLS]
    rows += ["", "| group vs K-GT | cell | success diff (pts) [95%] | closing median diff (deg) [95%] | approach median diff (deg) [95%] | pairs | verdict |",
             "|---|---|---|---|---|---|---|"]
    for g in s6.GROUPS:
        for c in s6.CELLS:
            x = summary["compare"][g][c]
            s, cl, ap = x["success"], x["closing_deg"], x["approach_deg"]
            ci = lambda d, k=1.0: "-" if not d.get("ci95") else f"[{d['ci95'][0] * k:+.1f}, {d['ci95'][1] * k:+.1f}]"  # noqa: E731
            rows.append(f"| {g} | {c} | {100 * s.get('difference', float('nan')):+.1f} {ci(s, 100)} | "
                        f"{cl.get('median_deg', float('nan')):+.1f} {ci(cl)} | {ap.get('median_deg', float('nan')):+.1f} {ci(ap)} | "
                        f"{s.get('pairs')} / {cl['pairs']} / {ap['pairs']} | {x['verdict']['verdict']} |")
    return "\n".join(rows) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--old", type=Path, default=W / "runs/rc365_category/s5_1_v1/eval")
    ap.add_argument("--new", type=Path, default=W / "runs/rc365_category/s6_2_v1/eval")
    args = ap.parse_args()
    rows = [r for r in read_rows(args.old / s6.REF / "episodes.jsonl") if r["condition"] in s6.CELLS]
    for group in s6.GROUPS:
        rows += read_rows(args.new / group / "episodes.jsonl")
    summary = s6.summary(rows) | {"audit": {g: audit_group(args.new / g, g) for g in s6.GROUPS}}
    (args.new / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.new / "table.md").write_text(table(summary))
    print(table(summary))
    print({g: (a["episodes"], a["all_ok"]) for g, a in summary["audit"].items()}, "mismatched:",
          {g: {c: p["mismatched"] for c, p in v.items()} for g, v in summary["pairing"].items()})


if __name__ == "__main__":
    main()
