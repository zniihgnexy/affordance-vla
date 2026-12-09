#!/usr/bin/env bash
# The queue job of S2-1 step 4: train the three heads. Run through scripts/server/submit_queue_job.sh, never directly.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"
ARGS=("$@")
set --
source envs/server/project_env.sh
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
python scripts/affordance/s2_1_train.py --config configs/affordance/s2_1_heads.yaml "${ARGS[@]}"
