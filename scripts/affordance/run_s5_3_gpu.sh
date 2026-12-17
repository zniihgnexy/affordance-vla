#!/usr/bin/env bash
# The queue jobs of S5-3 (route A): `features`, `train`, `predict`. Run through scripts/server/submit_queue_job.sh, never directly.
#   ... -- bash $PWD/scripts/affordance/run_s5_3_gpu.sh train --variants main no_vlm
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"
STEP="$1"; shift
ARGS=("$@")
set --
source envs/server/project_env.sh
export PYTHONPATH="$REPO:${PYTHONPATH:-}" HF_HUB_OFFLINE=1
python "scripts/affordance/s5_3_${STEP}.py" "${ARGS[@]}"
