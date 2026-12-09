#!/usr/bin/env bash
# R0 review (AFFO-65), step 1 on the GPU as a queue job: the dense map of every S3-2 episode start, from the same device and
# dtype as the run that wrote `plans/` (`scripts/affordance/r0_recompute_maps.py --device cuda`). About 2 minutes of one card.
# NOT submitted: it needs the VLA Lead's approval (AFFO-65 limits the review to the CPU). Run through the queue only:
#   bash scripts/server/submit_queue_job.sh 164 r0_recompute 16000 1 "cards=0 1 2 3 5 6 7" -- \
#       bash $PWD/scripts/affordance/run_r0_recompute_gpu.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO"
ARGS=("$@")
set --
source envs/server/project_env.sh
export PYTHONPATH="$REPO:${PYTHONPATH:-}" HF_HUB_OFFLINE=1
python scripts/affordance/r0_recompute_maps.py --device cuda --text model "${ARGS[@]}"
