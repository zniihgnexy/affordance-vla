"""S7-2: numbers of the registered run, from the attempt files (server, CPU only, no simulator; numpy).

Writes `<out>/report/summary.json` and `<out>/report/table.md`: success and failure classes per direction variant, the
scene counts of the registered targets (scenes with two directions whose closing lines differ by at least 30 degrees),
the plan against the execution, and a check that the plan stored with every kept episode
(`labels_moved/category_event.npz`, base frame) is the commanded closing line (rotated to the world with the base
orientation at the event step).

  source envs/server/project_env.sh; export PYTHONPATH=$PWD
  python scripts/affordance/s7_2_report.py --config configs/affordance/s7_2_directions.yaml
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from affordance_vla.affordance.record import line_angle_deg
from affordance_vla.analysis import s7_2_stats as st
from affordance_vla.config import load_config
from affordance_vla.sim.rc365_category_data import quat_to_mat

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"
REASONS = ("ok", "arrival", "knocked", "not_lifted", "slipped", "task_not_done", "error", "replay_failed")


def label_vs_commanded(out: Path, rows: list[dict]) -> dict:
    """Angle between the stored plan's closing line (base frame, at the event step) and the commanded one (world)."""
    errs = []
    for r in rows:
        if not r.get("kept"):
            continue
        sdir = out / "counterfactual/samples" / r["task"] / r["sample"]
        with np.load(sdir / "labels_moved/category_event.npz") as lab, np.load(sdir / "sample.npz") as z:
            step = int(lab["event_step"])
            world = quat_to_mat(z["state"][step, 3:7]) @ np.asarray(lab["closing"], float)
        errs.append(float(line_angle_deg(world, r["plan_world"]["closing"])))
    return {
        "n": len(errs),
        "max_deg": max(errs) if errs else None,
        "median_deg": float(np.median(errs)) if errs else None,
    }


def table(variants: dict, total: dict, scene: dict, plan: dict, verdicts: dict) -> str:
    head = "| variant | tried | kept | " + " | ".join(REASONS[1:]) + " |\n|" + "---|" * (3 + len(REASONS) - 1) + "\n"
    rows = ""
    for name, d in sorted(variants.items()):
        rows += (
            f"| {name} | {d['tried']} | {d['kept']} | "
            + " | ".join(str(d["reasons"].get(k, 0)) for k in REASONS[1:])
            + " |\n"
        )
    rows += (
        "| all | " + f"{sum(v['tried'] for v in variants.values())} | {sum(v['kept'] for v in variants.values())} | "
    )
    rows += " | ".join(str(total.get(k, 0)) for k in REASONS[1:]) + " |\n"
    s, c = scene, plan["closing_err_deg"]
    lines = [
        head + rows,
        f"Scenes {s['scenes']}: with a kept direction {s['scenes_with_a_kept_direction']}, with two kept directions "
        f"{s['scenes_with_two_kept_directions']}, with two kept directions >= 30 deg apart "
        f"{s['scenes_with_a_qualifying_pair']} ({100 * s['share_with_a_qualifying_pair']:.1f} %).",
        f"Closing-line difference of two kept directions in one scene: median over all {s['pairs']} pairs "
        f"{s['pair_difference_median_all_pairs_deg']:.1f} deg; median of each scene's largest pair "
        f"{s['pair_difference_median_largest_per_scene_deg']:.1f} deg.",
        f"Executed against planned (kept episodes): closing line median {c['median']:.2f} deg "
        f"(p90 {c['p90']:.2f}, max {c['max']:.2f}), approach axis median {plan['approach_err_deg']['median']:.2f} deg.",
        "Targets: "
        + "; ".join(f"{k}: {'reached' if v['reached'] else 'NOT reached'} ({v['value']})" for k, v in verdicts.items()),
    ]
    return "\n\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config, args.set)
    d = cfg["directions"]
    out = Path(os.environ.get("W", DEFAULT_WORK_DIR)) / cfg["out"]
    rows = st.load_attempts(out)
    variants = st.per_variant(rows)
    scene = st.scene_summary(rows, d["pair_min_deg"], d["pair_tolerance_deg"])
    plan = st.plan_vs_execution(rows)
    verdicts = st.verdicts(scene, plan, d["pair_min_deg"], d["pair_tolerance_deg"])
    sens = st.scene_summary(st.without_pushed(rows), d["pair_min_deg"], d["pair_tolerance_deg"])
    sens["pushed_kept_episodes"] = sum(st.is_pushed(x) for x in rows)
    (out / "report").mkdir(exist_ok=True)
    (out / "report/sensitivity.json").write_text(json.dumps(sens, indent=1))
    result = {
        "attempts": len(rows),
        "by_variant": variants,
        "reasons_total": st.reasons_total(rows),
        "scenes": scene,
        "variant_pairs_both_kept": st.variant_pair_counts(rows),
        "plan_vs_execution": plan,
        "stored_plan_vs_commanded": label_vs_commanded(out, rows),
        "targets": verdicts,
    }
    (out / "report").mkdir(exist_ok=True)
    (out / "report/summary.json").write_text(json.dumps(result, indent=1))
    text = table(variants, result["reasons_total"], scene, plan, verdicts)
    (out / "report/table.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
