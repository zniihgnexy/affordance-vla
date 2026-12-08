"""AFFO-55 acceptance check 1 (CPU): the four interfaces use the same base, data and schedule; only `plan` differs.

Compares the resolved config of every interface (R2 route A, R3 route D: AFFO-20's files; F, M: S2-2's) with R2's, and
the configs the finished runs recorded (`config_source.yaml` of `runs/robocasa365_starvla/<run>`, written when the run
started) with the files, so that "R2 and R3 are re-used" rests on what they were trained with. Writes
`<out>/config_compare.json` and `config_compare.md`; the exit code is 1 if a key outside the allowed sections differs.

  /data/xinyizheng/envs/starvla/bin/python scripts/rc365/s2_2_compare_configs.py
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
FILES = {"R2": "configs/rc365/plan_obedience/R2.yaml", "R3": "configs/rc365/plan_obedience/R3.yaml",
         "F": "configs/rc365/s2_2/F.yaml", "M": "configs/rc365/s2_2/M.yaml"}
RUNS = {"R2": "affo20_R2", "R3": "affo20_R3", "F": "s2_2_F", "M": "s2_2_M"}
ALLOWED = ("run_id", "framework.plan", "datasets.vla_data.plan")  # the sections an interface may change


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="runs/affordance_module/s2_2_injection_v1/config_compare")
    out = W / parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    files = {k: load_config(REPO / v) for k, v in FILES.items()}
    report: dict = {"files_vs_R2": {}, "recorded_vs_file": {}, "recorded_vs_recorded_R2": {}}
    bad = False
    for name, config in files.items():
        diff = differences(files["R2"], config)
        extra = outside_sections(diff, ALLOWED)
        report["files_vs_R2"][name] = {"differs_in": sorted(diff), "outside_plan": extra}
        bad |= bool(extra)
    recorded = {}
    for name, run in RUNS.items():
        path = W / "runs/robocasa365_starvla" / run / "config_source.yaml"
        if path.exists():
            recorded[name] = yaml.safe_load(path.read_text())
            diff = differences(files[name], recorded[name])
            report["recorded_vs_file"][name] = {"differs_in": sorted(diff)}
            bad |= bool(diff)
    for name, config in recorded.items():
        diff = differences(recorded["R2"], config)
        extra = outside_sections(diff, ALLOWED)
        report["recorded_vs_recorded_R2"][name] = {"differs_in": sorted(diff), "outside_plan": extra}
        bad |= bool(extra)
    report["same_apart_from_plan"] = not bad
    (out / "config_compare.json").write_text(json.dumps(report, indent=1))
    lines = ["# Config comparison: the interfaces differ only in `plan` (and the run id)\n",
             f"**Result: {'PASS' if not bad else 'FAIL'}**\n",
             "| interface | file differs from R2's in | key outside plan |\n| --- | --- | --- |\n"]
    lines += [f"| {k} | {', '.join(v['differs_in']) or '-'} | {', '.join(v['outside_plan']) or '-'} |\n"
              for k, v in report["files_vs_R2"].items()]
    lines += ["\n| run | recorded config_source.yaml differs from R2's recorded one in | outside plan |\n| --- | --- | --- |\n"]
    lines += [f"| {k} | {', '.join(v['differs_in']) or '-'} | {', '.join(v['outside_plan']) or '-'} |\n"
              for k, v in report["recorded_vs_recorded_R2"].items()]
    lines += ["\n| run | recorded config differs from its file in |\n| --- | --- |\n"]
    lines += [f"| {k} | {', '.join(v['differs_in']) or '-'} |\n" for k, v in report["recorded_vs_file"].items()]
    (out / "config_compare.md").write_text("".join(lines))
    print("".join(lines))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
