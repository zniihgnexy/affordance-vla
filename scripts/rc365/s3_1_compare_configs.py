"""AFFO-59 acceptance check 2 (CPU): L1 and L2 differ from S2-2's route F only in `plan` (and the run id).

Compares the resolved config files of L1 and L2 with `configs/rc365/s2_2/F.yaml`, and the configs the finished runs
recorded (`config_source.yaml` of `runs/robocasa365_starvla/<run>`, written at the start) with the files and with
the recorded F. Also the learning rates the train logs printed just before the 4000-step checkpoint was saved
(cosine schedule over SCHEDULE_STEPS = 12000, the same for the three runs). Writes `<out>/config_compare.json` and
`config_compare.md`; the exit code is 1 if a key outside the allowed sections differs.

  /data/xinyizheng/envs/starvla/bin/python scripts/rc365/s3_1_compare_configs.py
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from affordance_vla.analysis.config_diff import differences, outside_sections  # noqa: E402
from affordance_vla.config import load_config  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
FILES = {"L3": "configs/rc365/s2_2/F.yaml", "L1": "configs/rc365/s3_1/L1.yaml", "L2": "configs/rc365/s3_1/L2.yaml"}
RUNS = {"L3": "s2_2_F", "L1": "s3_1_L1", "L2": "s3_1_L2"}
ALLOWED = ("run_id", "framework.plan")  # `datasets.vla_data.plan` must be identical in all three


def learning_rate_at(run: str, step: int) -> dict[str, float]:
    """The learning rates the train log printed last before the checkpoint of `step` was saved ({} if not saved)."""
    text = (W / "runs/robocasa365_starvla" / run / "train.log").read_text(errors="ignore")
    saved = re.search(rf"Checkpoint saved at \S*steps_{step}\b", text)
    if not saved:
        return {}
    found = re.findall(r"'learning_rate/(\w+)'\s*:\s*([0-9.e+-]+)", text[:saved.start()])
    return {name: float(value) for name, value in found[-3:]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="runs/affordance_module/s3_1_content_v1/config_compare")
    out = W / parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    files = {k: load_config(REPO / v) for k, v in FILES.items()}
    recorded = {k: yaml.safe_load((W / "runs/robocasa365_starvla" / run / "config_source.yaml").read_text())
                for k, run in RUNS.items() if (W / "runs/robocasa365_starvla" / run / "config_source.yaml").exists()}
    report: dict = {"files_vs_L3": {}, "recorded_vs_file": {}, "recorded_vs_recorded_L3": {}}
    bad = False
    for name in ("L1", "L2"):
        diff = differences(files["L3"], files[name])
        report["files_vs_L3"][name] = {"differs_in": sorted(diff), "outside_plan": outside_sections(diff, ALLOWED)}
        bad |= bool(report["files_vs_L3"][name]["outside_plan"])
    for name, config in recorded.items():
        diff = differences(files[name], config)
        report["recorded_vs_file"][name] = {"differs_in": sorted(diff)}
        bad |= bool(diff)
        if name != "L3" and "L3" in recorded:
            diff = differences(recorded["L3"], config)
            extra = outside_sections(diff, ALLOWED)
            report["recorded_vs_recorded_L3"][name] = {"differs_in": sorted(diff), "outside_plan": extra}
            bad |= bool(extra)
    report["learning_rate_at_4000"] = {k: learning_rate_at(run, 4000) for k, run in RUNS.items()
                                       if (W / "runs/robocasa365_starvla" / run / "train.log").exists()}
    report["same_apart_from_plan"] = not bad
    (out / "config_compare.json").write_text(json.dumps(report, indent=1))
    lines = ["# Config comparison: L1, L2 differ from S2-2's F (= L3) only in `framework.plan` and the run id\n\n"]
    for part, rows in report.items():
        lines.append(f"## {part}\n\n```\n{json.dumps(rows, indent=1)}\n```\n\n" if isinstance(rows, dict) else
                     f"**{part}: {rows}**\n")
    (out / "config_compare.md").write_text("".join(lines))
    print("".join(lines))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
