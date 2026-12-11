#!/usr/bin/env bash
# AFFO-59 (S3-1): train one plan-content level, L1 or L2, for 4000 steps of the 12000-step schedule, ONE card, as a job for the
# shared GPU queue. It is scripts/rc365/run_s2_2_train_gpu.sh with the S3-1 config: configs/rc365/s3_1/$LEVEL.yaml (route F with
# framework.plan.keep), from the AFFO-16 base checkpoint, checkpoints at 2000 and 4000, learning rate over SCHEDULE_STEPS (12000).
#   LEVEL  L1 | L2       outputs: $W/runs/robocasa365_starvla/s3_1_$LEVEL/      TRIAL=1: 300 steps
# Submit (never run directly), from the repo root:
#   bash scripts/server/submit_queue_job.sh 164 s3_1_train_L1 40000 1 "cards=0 1 2 3 5" -- \
#       env LEVEL=L1 bash $PWD/scripts/rc365/run_s3_1_train_gpu.sh
set -uo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
LEVEL="${LEVEL:?LEVEL is required (L1 or L2)}"
export CONFIG="configs/rc365/s3_1/$LEVEL.yaml" RUN="${RUN:-s3_1_$LEVEL}"
export STEPS="${STEPS:-4000}" SAVE="${SAVE:-2000}" SCHEDULE_STEPS="${SCHEDULE_STEPS:-12000}"
W="${W:-/mnt/nas/xinyizheng/affordance_vla}"
mkdir -p "$W/runs/robocasa365_starvla/$RUN"
echo "s3_1: level=$LEVEL steps=$STEPS schedule_steps=$SCHEDULE_STEPS save=$SAVE queue_job=${QUEUE_JOB:-${GPU_INDEX:+card $GPU_INDEX}}" \
  >> "$W/runs/robocasa365_starvla/$RUN/versions.txt"
exec bash "$REPO/scripts/rc365/run_train_plan_gpu.sh"
