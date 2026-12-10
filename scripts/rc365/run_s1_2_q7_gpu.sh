#!/usr/bin/env bash
# AFFO-53 Q7 (GPU queue job, ONE card, at most CONFIG's infer.budget_minutes): the policy's chunks on every snapshot variant.
# Needs the snapshots (s1_2_q7_alternates.py then s1_2_q7_frames.py) and the merged 4k / 8k checkpoints
# (scripts/rc365/s1_2_q7_merge.sh). Restartable: a checkpoint whose pred_*.npz exists is skipped.
#   bash scripts/server/submit_queue_job.sh 164 s1_2_q7 30000 1 "cards=0 1 2 3 5" -- \
#       bash $PWD/scripts/rc365/run_s1_2_q7_gpu.sh
set -uo pipefail
W="${W:-/mnt/nas/xinyizheng/affordance_vla}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="$W/repos/starVLA_rc365:$REPO" HF_HUB_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
mkdir -p "$W/logs/affo53"
/data/xinyizheng/envs/starvla/bin/python "$REPO/scripts/rc365/s1_2_q7_infer.py" --config "${CONFIG:-configs/s1_2/q7.yaml}" \
  >> "$W/logs/affo53/q7_infer.log" 2>&1
