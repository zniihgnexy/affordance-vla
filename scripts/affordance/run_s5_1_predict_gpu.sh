#!/usr/bin/env bash
# AFFO-66 (S5-1): K-Pred's maps -> records (scripts/affordance/s5_1_predict_plans.py) as one job for the shared GPU queue.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"
ARGS=("$@")
set --
source envs/server/project_env.sh
export PYTHONPATH="$REPO:$REPO/scripts/affordance:${PYTHONPATH:-}" HF_HUB_OFFLINE=1
python scripts/affordance/s5_1_predict_plans.py "${ARGS[@]}"
