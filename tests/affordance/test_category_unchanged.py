"""AFFO-63 (S4-1): the `demo` / `template` label sources are bit-for-bit unchanged.

Needs the server (the robocasa365 simulator, the NAS and the S1-1 run `s1_1_labels_v3`): skipped elsewhere.
The check runs in the environment of `envs/server/robocasa365_env.sh`: the pictures depend on the renderer settings
of that environment, so the test sources it itself instead of using the interpreter of the calling shell.
"""

from __future__ import annotations

import os
import shlex
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
REFERENCE = WORK / "runs/affordance_module/s1_1_labels_v3/samples"
ENV_SCRIPT = REPO / "envs/server/robocasa365_env.sh"


def _in_sim_env(command: str) -> subprocess.CompletedProcess:
    """Run `command` in a bash that has sourced the simulator environment (`$RC365_PYTHON` is set there)."""
    script = (
        f"source {shlex.quote(str(ENV_SCRIPT))} >/dev/null 2>&1; export PYTHONPATH={shlex.quote(str(REPO))}; {command}"
    )
    return subprocess.run(["bash", "-c", script], cwd=REPO, capture_output=True, text=True)


def _has_simulator() -> bool:
    return ENV_SCRIPT.is_file() and _in_sim_env('"$RC365_PYTHON" -c "import robocasa"').returncode == 0


pytestmark = pytest.mark.skipif(
    not (_has_simulator() and REFERENCE.is_dir()), reason="needs the server simulator and the S1-1 run"
)


def test_demo_and_template_sources_are_unchanged(tmp_path):
    out = str(tmp_path / "unchanged_check")  # absolute: tests do not write into the delivered run folder
    run = _in_sim_env(f'"$RC365_PYTHON" scripts/affordance/s4_1_check_unchanged.py --out {shlex.quote(out)}')
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
