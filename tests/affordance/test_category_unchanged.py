"""AFFO-63 (S4-1): the `demo` / `template` label sources are bit-for-bit unchanged.

Needs the server (the robocasa365 simulator, the NAS and the S1-1 run `s1_1_labels_v3`): skipped elsewhere. Run it with
`source envs/server/robocasa365_env.sh` so that `RC365_PYTHON` is set.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
REFERENCE = WORK / "runs/affordance_module/s1_1_labels_v3/samples"

pytestmark = pytest.mark.skipif(
    not (os.environ.get("RC365_PYTHON") and REFERENCE.is_dir()), reason="needs the server simulator and the S1-1 run"
)


def test_demo_and_template_sources_are_unchanged():
    out = "runs/rc365_category/s4_1_v1/unchanged_check_pytest"
    run = subprocess.run(
        [os.environ["RC365_PYTHON"], str(REPO / "scripts/affordance/s4_1_check_unchanged.py"), "--out", out],
        cwd=REPO,
        env={**os.environ, "PYTHONPATH": str(REPO)},
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
