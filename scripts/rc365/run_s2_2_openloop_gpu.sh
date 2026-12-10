#!/usr/bin/env bash
# AFFO-55 open-loop gain (GPU queue job, ONE card, at most infer.budget_minutes of configs/rc365/s2_2/openloop.yaml): the
# policy's chunks on every held-out snapshot variant, for R2, R3, F, M at 2000 and 4000 steps. Needs the snapshots and the
# merged checkpoints (scripts/rc365/s2_2_merge.sh). Restartable: a checkpoint whose pred_*.npz exists is skipped.
#   bash scripts/server/submit_queue_job.sh 164 s2_2_openloop 30000 1 "cards=0 1 2 3 5" -- bash $PWD/scripts/rc365/run_s2_2_openloop_gpu.sh
set -uo pipefail
W="${W:-/mnt/nas/xinyizheng/affordance_vla}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="$W/repos/starVLA_rc365:$REPO" HF_HUB_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
mkdir -p "$W/logs/affo55"
/data/xinyizheng/envs/starvla/bin/python "$REPO/scripts/rc365/s1_2_q7_infer.py" \
  --config "${CONFIG:-configs/rc365/s2_2/openloop.yaml}" >> "$W/logs/affo55/openloop_infer.log" 2>&1
