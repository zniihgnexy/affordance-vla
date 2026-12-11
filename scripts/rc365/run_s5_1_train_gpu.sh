#!/usr/bin/env bash
# AFFO-66 (S5-1): train K-GT (route F on category-level plans and the S4-1 counterfactual episodes) for 4000 steps of the
# 12000-step schedule, ONE card, as a job for the shared GPU queue. It is scripts/rc365/run_s2_2_train_gpu.sh with the S5-1
# config (configs/rc365/s5_1/K_GT.yaml), the S5-1 data registry and the data root of scripts/rc365/s5_1_build_data.py (EXTRA
# overrides the data root of run_train_plan_gpu.sh). Same base checkpoint, schedule and checkpoints (2000, 4000) as S2-2.
#   RUN [s5_1_K_GT]   STEPS [4000]   SAVE [2000]   TRIAL=1: 300 steps; a short trial: RUN=s5_1_trial STEPS=40 SAVE=100000
# Submit (never run directly), from the repo root:
#   bash scripts/server/submit_queue_job.sh 164 s5_1_train_K_GT 40000 1 "cards=0 1 2 3 5" -- bash $PWD/scripts/rc365/run_s5_1_train_gpu.sh
set -uo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
W="${W:-/mnt/nas/xinyizheng/affordance_vla}"
STARVLA="${STARVLA:-$W/repos/starVLA_rc365}"
export CONFIG="configs/rc365/s5_1/K_GT.yaml" RUN="${RUN:-s5_1_K_GT}"
export STEPS="${STEPS:-4000}" SAVE="${SAVE:-2000}" SCHEDULE_STEPS="${SCHEDULE_STEPS:-12000}"
registry="$STARVLA/examples/simBenchmarks/AFFO66_rc365/train_files/data_registry"
mkdir -p "$registry" "$W/runs/robocasa365_starvla/$RUN"
cp "$REPO/configs/rc365/data_registry_s5_1/data_config.py" "$registry/data_config.py"
export EXTRA="--datasets.vla_data.data_root_dir $W/runs/rc365_category/s5_1_v1/data_root ${EXTRA:-}"
echo "s5_1: K_GT steps=$STEPS schedule_steps=$SCHEDULE_STEPS save=$SAVE queue_job=${QUEUE_JOB:-${GPU_INDEX:+card $GPU_INDEX}}" \
  >> "$W/runs/robocasa365_starvla/$RUN/versions.txt"
exec bash "$REPO/scripts/rc365/run_train_plan_gpu.sh"
