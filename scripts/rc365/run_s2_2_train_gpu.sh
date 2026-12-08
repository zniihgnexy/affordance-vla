#!/usr/bin/env bash
# AFFO-55 (S2-2): train one new plan interface, F (FiLM) or M (map token), for 4000 steps of AFFO-20's 12000-step schedule,
# ONE card, as a job for the shared GPU queue. It is scripts/rc365/run_train_plan_gpu.sh with the S2-2 settings:
# configs/rc365/s2_2/$ARM.yaml, from the AFFO-16 base checkpoint, checkpoints at 2000 and 4000, the learning-rate schedule
# over SCHEDULE_STEPS (12000, as R2/R3) so the 4000-step checkpoint is the one R2's and R3's run passed at 4000.
#   ARM  F | M       outputs: $W/runs/robocasa365_starvla/s2_2_$ARM/        TRIAL=1: 300 steps (memory and step time)
# Submit (never run directly), from the repo root:
#   bash scripts/server/submit_queue_job.sh 164 s2_2_F 40000 1 "cards=1 2 3 5" -- \
#       env ARM=F bash $PWD/scripts/rc365/run_s2_2_train_gpu.sh
set -uo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
ARM="${ARM:?ARM is required (F or M)}"
export CONFIG="configs/rc365/s2_2/$ARM.yaml" RUN="${RUN:-s2_2_$ARM}"
export STEPS="${STEPS:-4000}" SAVE="${SAVE:-2000}" SCHEDULE_STEPS="${SCHEDULE_STEPS:-12000}"
W="${W:-/mnt/nas/xinyizheng/affordance_vla}"
mkdir -p "$W/runs/robocasa365_starvla/$RUN"
echo "s2_2: arm=$ARM steps=$STEPS schedule_steps=$SCHEDULE_STEPS save=$SAVE queue_job=${QUEUE_JOB:-${GPU_INDEX:+card $GPU_INDEX}}" \
  >> "$W/runs/robocasa365_starvla/$RUN/versions.txt"
exec bash "$REPO/scripts/rc365/run_train_plan_gpu.sh"
