#!/usr/bin/env bash
# AFFO-20 trial (GPU queue job, ONE card): the route A numerical check, then 300 steps of R2 (route A) and 300 of R3 (route D),
# each with its peak memory and step time in the run folder (affo20_trial_R2, affo20_trial_R3: train.log, PEAK_MEMORY.txt).
#   bash scripts/server/submit_queue_job.sh 164 rc365_affo20_trial 40000 1 "cards=1 2 3 5 6 7" -- \
#       bash $PWD/scripts/rc365/run_plan_trial_gpu.sh
set -uo pipefail
W="${W:-/mnt/nas/xinyizheng/affordance_vla}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
export PYTHONPATH="$W/repos/starVLA_rc365:$REPO" HF_HUB_OFFLINE=1 WANDB_MODE=disabled
mkdir -p "$W/logs/affo20"
/data/xinyizheng/envs/starvla/bin/python "$REPO/scripts/rc365/check_plan_interface.py" > "$W/logs/affo20/check_plan_interface.log" 2>&1
for R in R2 R3; do
  RUN="affo20_trial_$R" CONFIG="configs/rc365/plan_obedience/$R.yaml" TRIAL=1 bash "$REPO/scripts/rc365/run_train_plan_gpu.sh"
done
