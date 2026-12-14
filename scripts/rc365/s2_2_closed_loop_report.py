"""AFFO-55 closed loop (CPU, numpy): follow rate FR and success of the S2-2 models, every episode in the denominator.

Reads `<closed_loop>/s2_2_<NAME>_<STEP>_plan_A/episodes.jsonl` of the models in the config and the planned contacts
of AFFO-53's `s1_2_q1_contacts.py` (a function of the episode seed alone; reused, read-only). Scoring is S1-2's Q1:
`followed` = the first interaction within 3 / 5 cm of the contact the policy was given, `original` = given the moved
plan, within that distance of the true contact; `f` = the paired displacement of the gripper (moved run minus true
run, along the shift, in units of 10 cm). Success is given the TRUE plan (no edit), and also given the moved plan.
Intervals: 95 %, episodes resampled. Writes `closed_loop_summary.json` and `closed_loop_tables.md` under `out`.

  /data/xinyizheng/envs/starvla/bin/python scripts/rc365/s2_2_closed_loop_report.py \
      --config configs/rc365/s2_2/closed_loop.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from s1_2_q1_rescore import read_contacts, read_rows  # noqa: E402

from affordance_vla.analysis.plan_follow_rescore import summarise_model  # noqa: E402
from affordance_vla.config import load_config, resolved  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))


def pct(block: dict, digits: int = 0) -> str:
    return f"{100 * block['share']:.{digits}f}% [{100 * block['low']:.{digits}f}, {100 * block['high']:.{digits}f}]"


def table(summary: dict, radii: list[int]) -> str:
    head = ("| model | N true / moved | success, true plan | success, moved plan | "
            + " | ".join(f"followed {r} cm | original {r} cm" for r in radii)
            + " | f mean [95%] | f median | f >= 0.5 |\n")
    out = [head, "| " + " | ".join(["---"] * (7 + 2 * len(radii))) + " |\n"]
    for name, s in summary.items():
        true, moved = s["given"]["true"]["all"], s["given"]["moved"]["all"]
        cells = []
        for r in radii:
            o = moved[f"outcome_{r}"]
            cells += [f"{o['counts']['followed']}/{moved['n']} ({pct(o['followed'])})",
                      f"{o['counts']['original']}/{moved['n']}"]
        f = s["f"]["all"]
        ok = f"{true['success']['k']}/{true['n']} ({pct(true['success'])})"
        out.append(f"| {name} | {true['n']} / {moved['n']} | {ok} | "
                   f"{moved['success']['k']}/{moved['n']} ({pct(moved['success'])}) | {' | '.join(cells)} | "
                   f"{f['f']['mean']:.2f} [{f['f']['low']:.2f}, {f['f']['high']:.2f}] | {f['f']['median']:.2f} | "
                   f"{f['share_f_ge_half']['k']}/{f['share_f_ge_half']['n']} |\n")
    return "".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = parser.parse_args()
    cfg = load_config(REPO / args.config, args.set)["closed_loop"]
    contacts = read_contacts(W / cfg["contacts"])
    summary, missing = {}, []
    for name, run in cfg["models"].items():
        path = W / cfg["eval_root"] / f"{run}_plan_A" / "episodes.jsonl"
        if not path.exists():
            missing.append(name)
            continue
        rows = [r for r in read_rows(path) if r["condition"] == "A"]
        summary[name] = summarise_model(rows, contacts, cfg["radii_m"], cfg["shift_m"], cfg["n_boot"], cfg["seed"])
    out = W / cfg["out"]
    out.mkdir(parents=True, exist_ok=True)
    radii = [int(round(r * 100)) for r in cfg["radii_m"]]
    for s in summary.values():
        s.pop("pairs", None)
    (out / "closed_loop_summary.json").write_text(json.dumps(
        {"models": summary, "not_run": missing, "config": resolved(load_config(REPO / args.config, args.set),
                                                                    args.config, args.set, REPO)["_source"]},
        indent=1, default=float))
    text = ("# Closed loop (condition A, seen kitchens and objects): follow rate and success, every episode counted\n\n"
            "Followed / original: given the plan moved by 10 cm, the first interaction within r of the moved / the "
            "true contact. f: paired displacement of the gripper along the shift in 10 cm (1 = followed fully).\n\n"
            + table(summary, radii) + (f"\nNot run: {', '.join(missing)}\n" if missing else ""))
    (out / "closed_loop_tables.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
