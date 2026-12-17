#!/usr/bin/env bash
# AFFO-66 (S5-1): the K-Pred map head, features then 3 seeds of the residual dense head, as ONE job for the shared GPU queue.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"
source envs/server/project_env.sh
export PYTHONPATH="$REPO:${PYTHONPATH:-}" HF_HUB_OFFLINE=1
python scripts/affordance/s2_1_features.py --config configs/affordance/s5_1_heads.yaml
python scripts/affordance/s2_1_train.py --config configs/affordance/s5_1_heads.yaml
