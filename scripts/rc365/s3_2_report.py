"""S3-2 closed loop (CPU, numpy): the 80 episodes with the plan made from a learned map, against FiLM F's true-plan run.

Reads `<run>/closed_loop/<name>/episodes.jsonl` (`scripts/rc365/run_s3_2_eval_gpu.sh`) and AFFO-55's F 4000-step run
(`s2_2_F_4000_plan_A`, the rows given the true plan; read only) and writes `<run>/closed_loop_summary.json` and
`closed_loop_tables.md`: success and the first event within 3 / 5 cm of the true and of the predicted contact (paired
with F's true-plan episodes of the same seeds), the failure classes (`affordance_vla/analysis/s3_2_attribution.py`)
overall
and per task, the confidence AUROC for "map wrong", what came from the truth, and the frame checks. Every episode is in
every denominator; the script stops if the run does not hold the 80 episodes.

  python scripts/rc365/s3_2_report.py --config configs/rc365/s3_2/closed_loop_pred.yaml
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from affordance_vla.analysis.s3_2_attribution import CLASSES, SUBCLASSES, attribution, paired
from affordance_vla.config import load_config

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
REF = "runs/affordance_module/s2_2_injection_v1/closed_loop/s2_2_F_4000_plan_A/episodes.jsonl"
LABELS = {
    "map_wrong": "map wrong",
    "not_followed": "map right, action did not follow",
    "followed_failed": "followed, not successful",
    "success": "success",
}


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def md_table(rows: list[list[str]], header: list[str]) -> str:
    return (
        "\n".join(
            ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows]
        )
        + "\n"
    )


def attribution_tables(att: dict) -> str:
    cols = ["n", *CLASSES]
    rows = [
        [t if t != "all" else "**all**", *(str(b[c]) for c in cols)]
        for t, b in [("all", att["all"]), *att["by_task"].items()]
    ]
    a = att["all"]
    sub = md_table([[s, str(a["map_wrong_by"][s])] for s in SUBCLASSES], ["map wrong: kind", "episodes"])
    succ = md_table(
        [[LABELS[c], str(a[c]), str(a["success_by_class"][c])] for c in CLASSES],
        ["class", "episodes", "of them successful"],
    )
    return md_table(rows, ["task", "episodes", *(LABELS[c] for c in CLASSES)]) + "\n" + sub + "\n" + succ


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="configs/rc365/s3_2/closed_loop_pred.yaml")
    ap.add_argument("--run", default="s3_2_F_4000_pred_plan")
    ap.add_argument("--out", default="runs/affordance_module/s3_2_end_to_end_v1")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config)
    out = W / args.out
    rows = read(out / "closed_loop" / args.run / "episodes.jsonl")
    ref = [r for r in read(W / REF) if r.get("plan_given") == "true" and r["index"] < cfg["episodes"]]
    expected = len(cfg["tasks"]) * cfg["episodes"]
    if len(rows) != expected or len({(r["task"], r["index"]) for r in rows}) != expected:
        raise SystemExit(f"expected {expected} distinct episodes, found {len(rows)}")
    att, pair = attribution(rows), paired(rows, ref)
    matched = [r["plan"]["frame_match"] for r in rows]
    gt_free = sum(1 for r in rows if r["plan"]["record"] is None)
    summary = {
        "episodes": len(rows),
        "attribution": att,
        "paired_with_F_true_plan": pair,
        "frame_match": {"pixels": sum(m["pixels"] for m in matched), "base_body": sum(m["base_body"] for m in matched)},
        "nothing_decoded": gt_free,
        "gt_fields": rows[0]["plan"]["gt_fields"],
        "map_fields": rows[0]["plan"]["map_fields"],
        "head": rows[0]["plan"]["head"],
    }
    (out / "closed_loop_summary.json").write_text(json.dumps(summary, indent=1))
    a = pair["success_diff"]
    md = [
        f"# S3-2 closed loop: {len(rows)} episodes, plan from the learned map\n",
        f"Success {pair['success_new']}/{pair['n']} with the map's plan, "
        f"{pair['success_ref']}/{pair['n']} with the true plan "
        f"(F 4k, same seeds): difference {a['value']:+.2f} [{a['low']:+.2f}, {a['high']:+.2f}] "
        f"(paired, episodes resampled); both {pair['both_success']}, only map {pair['only_new']}, "
        f"only true {pair['only_ref']}.\n",
        md_table(
            [[k, f"{v['new']}/{pair['n']}", f"{v['ref']}/{pair['n']}"] for k, v in pair["first_event_to_true"].items()],
            ["first event within … of the TRUE contact", "map's plan", "true plan"],
        ),
        md_table(
            [
                [k, f"{v['new']}/{pair['n']}", f"{v['ref (its given contact = the true one)']}/{pair['n']}"]
                for k, v in pair["first_event_to_pred"].items()
            ],
            [
                "first event within … of the GIVEN contact",
                "map's plan (the predicted contact)",
                "true plan (the true contact)",
            ],
        ),
        "## Failure classes\n",
        attribution_tables(att),
    ]
    au = att["auroc_confidence_for_map_wrong"]
    md.append(
        f"\nAUROC of the chosen candidate's confidence for 'map wrong' (low confidence = wrong): "
        f"{au['value']:.2f} [{au['low']:.2f}, {au['high']:.2f}] ({au['n_wrong']} wrong of {au['n']})\n"
        if au["value"] is not None
        else "\nAUROC: not defined (all or none of the episodes are map wrong)\n"
    )
    md.append(
        f"Frame checks (episodes whose start frames and base pose equal the ones the map was read from): pixels "
        f"{summary['frame_match']['pixels']}/{len(rows)}, base body {summary['frame_match']['base_body']}/{len(rows)}. "
        f"Fields from the simulator: {', '.join(summary['gt_fields'])} (and the end of the plan).\n"
    )
    (out / "closed_loop_tables.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
