#!/usr/bin/env bash
# S3-2 closed loop, step 2 as a queue job: the learned map of every episode start -> its record (scripts/affordance/s3_2_predict_plans.py).
# Run through scripts/server/submit_queue_job.sh, never directly. About 5 minutes on one card.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"
ARGS=("$@")
set --
source envs/server/project_env.sh
export PYTHONPATH="$REPO:${PYTHONPATH:-}" HF_HUB_OFFLINE=1
python scripts/affordance/s3_2_predict_plans.py "${ARGS[@]}"
