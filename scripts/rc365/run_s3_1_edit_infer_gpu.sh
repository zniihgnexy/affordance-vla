#!/usr/bin/env bash
# AFFO-59 (S3-1) single-field edits, open loop: the L3 policy (s2_2_F, 4000 steps) on the edit snapshots (GPU queue job, ONE card,
# at most infer.budget_minutes of configs/rc365/s3_1/edits.yaml). Needs the snapshots of scripts/rc365/s3_1_edit_frames.py.
# Restartable: a checkpoint whose pred_*.npz exists is skipped.
#   bash scripts/server/submit_queue_job.sh 164 s3_1_edit_infer 40000 1 "cards=0 1 2 3 5" -- bash $PWD/scripts/rc365/run_s3_1_edit_infer_gpu.sh
set -uo pipefail
W="${W:-/mnt/nas/xinyizheng/affordance_vla}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="$W/repos/starVLA_rc365:$REPO" HF_HUB_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
mkdir -p "$W/logs/affo59"
/data/xinyizheng/envs/starvla/bin/python "$REPO/scripts/rc365/s3_1_edit_infer.py" \
  --config "${CONFIG:-configs/rc365/s3_1/edits.yaml}" >> "$W/logs/affo59/edit_infer.log" 2>&1
