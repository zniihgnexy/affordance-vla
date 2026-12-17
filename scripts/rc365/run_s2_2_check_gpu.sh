#!/usr/bin/env bash
# AFFO-55: scripts/rc365/check_injection.py for ARM F and M as one queue job (about 3 minutes on one card).
#   bash scripts/server/submit_queue_job.sh 164 s2_2_check 30000 1 "cards=1 2 3 5" -- bash $PWD/scripts/rc365/run_s2_2_check_gpu.sh
set -uo pipefail
W="${W:-/mnt/nas/xinyizheng/affordance_vla}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="$W/repos/starVLA_rc365:$REPO" HF_HUB_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
mkdir -p "$W/logs/affo55"
for arm in ${ARMS:-F M}; do
  /data/xinyizheng/envs/starvla/bin/python "$REPO/scripts/rc365/check_injection.py" --config "configs/rc365/s2_2/$arm.yaml" \
    >> "$W/logs/affo55/check_injection.log" 2>&1
done
