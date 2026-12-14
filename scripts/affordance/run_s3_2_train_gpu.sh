#!/usr/bin/env bash
# The queue job of S3-2 step 2: train the residual-depth dense head (3 seeds). Run through scripts/server/submit_queue_job.sh, never directly.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"
ARGS=("$@")
set --
source envs/server/project_env.sh
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
python scripts/affordance/s2_1_train.py --config configs/affordance/s3_2_heads.yaml "${ARGS[@]}"
