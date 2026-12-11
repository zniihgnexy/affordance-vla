"""AFFO-66 acceptance check 2 (CPU): C0 and K-GT against S2-2's F, key by key.

C0 is AFFO-20's R0 at 4000 steps (no plan, same mixture, base checkpoint and 12000-step schedule as F), K-GT is F on
category-level plans and the S4-1 counterfactual episodes. Compares the resolved config files and the configs the finished runs
recorded (`config_source.yaml` of `runs/robocasa365_starvla/<run>`, written when a run started; the recorded K-GT and F also
carry the bookkeeping paths of the run). Writes `<out>/config_compare.{json,md}`; exit 1 if a key outside the listed sections differs.

  python scripts/rc365/s5_1_compare_configs.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from affordance_vla.analysis.config_diff import differences, outside_sections  # noqa: E402
from affordance_vla.config import load_config  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
FILES = {"F": "configs/rc365/s2_2/F.yaml", "C0": "configs/rc365/plan_obedience/R0.yaml", "K_GT": "configs/rc365/s5_1/K_GT.yaml"}
RUNS = {"F": "s2_2_F", "C0": "affo20_R0", "K_GT": "s5_1_K_GT"}
ALLOWED = {
    "C0": ("run_id", "framework.plan", "datasets.vla_data.plan"),  # no plan interface, no moved plans
    "K_GT": ("run_id", "datasets.vla_data.data_mix", "datasets.vla_data.plan.table", "datasets.vla_data.plan.cf_table"),
}
BOOKKEEPING = ("output_dir", "run_root_dir", "run_id", "trackers", "wandb_project", "wandb_entity", "datasets.vla_data.data_root_dir")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="runs/rc365_category/s5_1_v1/config_compare")
    out = W / parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    files = {k: load_config(REPO / v) for k, v in FILES.items()}
    report: dict = {"files_vs_F": {}, "recorded_vs_recorded_F": {}, "recorded_vs_file": {}}
    bad = False
    for name in ALLOWED:
        diff = differences(files["F"], files[name])
        extra = outside_sections(diff, ALLOWED[name])
        report["files_vs_F"][name] = {"differs_in": sorted(diff), "outside_allowed": extra}
        bad |= bool(extra)
    recorded = {}
    for name, run in RUNS.items():
        path = W / "runs/robocasa365_starvla" / run / "config_source.yaml"
        if path.exists():
            recorded[name] = yaml.safe_load(path.read_text())
            diff = [d for d in differences(files[name], recorded[name]) if not d.startswith(BOOKKEEPING)]
            report["recorded_vs_file"][name] = {"differs_in": sorted(diff)}
    for name in ALLOWED:
        if name in recorded and "F" in recorded:
            diff = differences(recorded["F"], recorded[name])
            extra = outside_sections(diff, ALLOWED[name] + BOOKKEEPING)
            report["recorded_vs_recorded_F"][name] = {"differs_in": sorted(diff), "outside_allowed": extra}
            bad |= bool(extra)
    report["same_apart_from_the_listed_keys"] = not bad
    report["allowed"] = {k: list(v) for k, v in ALLOWED.items()}
    (out / "config_compare.json").write_text(json.dumps(report, indent=1))
    lines = ["# Config comparison against S2-2's F\n", f"Same apart from the listed keys: **{not bad}**\n"]
    for part in ("files_vs_F", "recorded_vs_recorded_F", "recorded_vs_file"):
        lines.append(f"\n## {part}\n")
        for name, row in report[part].items():
            lines.append(f"- {name}: differs in {row['differs_in']}; outside the allowed keys: {row.get('outside_allowed', '-')}")
    (out / "config_compare.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
