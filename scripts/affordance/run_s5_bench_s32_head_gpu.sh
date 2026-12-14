#!/usr/bin/env bash
# S5 offline benchmark, reference (i): the S3-2 head on the benchmark frames, as a queue job (about 3 minutes on one card).
# Run through scripts/server/submit_queue_job.sh, never directly.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"
ARGS=("$@")
set --
source envs/server/project_env.sh
export PYTHONPATH="$REPO:${PYTHONPATH:-}" HF_HUB_OFFLINE=1
python scripts/affordance/s5_bench_s32_head.py "${ARGS[@]}"
