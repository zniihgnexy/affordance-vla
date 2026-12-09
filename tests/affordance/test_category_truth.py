"""AFFO-63 (S4-1): the test-time truth function `category_truth_record` on real scenes.

Needs the server (robocasa365 simulator, NAS data, the built category models): skipped elsewhere. Run it with
`source envs/server/robocasa365_env.sh` so that `RC365_PYTHON` is set.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
MODEL = WORK / "runs/rc365_category/s4_1_v1/model/mug_handle.npz"


def _has_simulator() -> bool:
    py = os.environ.get("RC365_PYTHON")
    return bool(py) and subprocess.run([py, "-c", "import robocasa"], capture_output=True).returncode == 0


pytestmark = pytest.mark.skipif(
    not (_has_simulator() and MODEL.is_file()), reason="needs the server simulator and the S4-1 models"
)


def test_truth_record_of_demonstrated_instances_is_category_level_base_frame_and_near_the_demo():
    run = subprocess.run(
        [
            os.environ["RC365_PYTHON"],
            str(REPO / "scripts/affordance/s4_1_truth_check.py"),
            "--config",
            "configs/affordance/s4_1_category.yaml",
            "--n",
            "1",
            "--out-file",
            "truth_check_pytest.json",
        ],
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(REPO)},
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    rows = json.loads((WORK / "runs/rc365_category/s4_1_v1/truth_check_pytest.json").read_text())
    assert {r["task"] for r in rows} == {"CoffeeSetupMug", "OpenDrawer"}
    for r in rows:
        assert r["source"] in ("category:mug_handle", "category:drawer_handle")
        assert r["frame"] == "base" and r["finite"]
        assert r["contact_to_demo_cm"] < 10.0  # the instance's own handle, not another place
    assert next(r for r in rows if r["task"] == "OpenDrawer")["motion_joint"]
