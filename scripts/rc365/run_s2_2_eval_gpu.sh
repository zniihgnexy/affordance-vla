#!/usr/bin/env bash
# AFFO-55 closed-loop evaluation of one S2-2 model as ONE job for the shared GPU queue: scripts/rc365/eval_policy.py on
# configs/rc365/plan_eval_A.yaml (AFFO-20's condition A: 8 tasks, the same episode seeds, every episode given the true and
# the plan moved by 10 cm), with the merged checkpoint of scripts/rc365/s2_2_merge.sh. At most 12 simulator processes.
#   NAME  R2 | R3 | F | M     STEP [4000]     MODE [A for R2, D for R3, else = NAME]
#   OVERRIDES  key=value config overrides, e.g. "episodes=10" (the first 10 of AFFO-20's 20 seeds per task)
# Outputs: $W/runs/affordance_module/s2_2_injection_v1/closed_loop/s2_2_${NAME}_${STEP}_plan_A/ (episodes.jsonl, states/, summary.json)
#   bash scripts/server/submit_queue_job.sh 164 s2_2_eval_F 40000 1 "cards=0 1 2 3 5" -- \
#       env NAME=F OVERRIDES="episodes=10" bash $PWD/scripts/rc365/run_s2_2_eval_gpu.sh
set -uo pipefail
W="${W:-/mnt/nas/xinyizheng/affordance_vla}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
STARVLA="${STARVLA:-$W/repos/starVLA_rc365}"
NAME="${NAME:?NAME is required (R2, R3, F or M)}"; STEP="${STEP:-4000}"
case "$NAME" in R2) TRAIN=affo20_R2; MODE=A;; R3) TRAIN=affo20_R3; MODE=D;; *) TRAIN="s2_2_$NAME"; MODE="$NAME";; esac
MODE="${MODE_OVERRIDE:-$MODE}"
OUTROOT="$W/runs/affordance_module/s2_2_injection_v1"
CKPT="$OUTROOT/merged/${TRAIN}_merged_${STEP}/checkpoints/steps_${STEP}_pytorch_model.pt"
source "$REPO/envs/server/robocasa365_env.sh"
export PYTHONPATH="$STARVLA:$REPO" HF_HUB_OFFLINE=1 EVAL_OUT_ROOT="$OUTROOT/closed_loop"
mkdir -p "$W/logs/affo55" "$EVAL_OUT_ROOT"
if [ ! -e "$CKPT" ]; then
  RUNS="$TRAIN" STEPS="$STEP" bash "$REPO/scripts/rc365/s2_2_merge.sh" > "$W/logs/affo55/merge_${TRAIN}_${STEP}.log" 2>&1
fi
# shellcheck disable=SC2086
"$RC365_PYTHON" "$REPO/scripts/rc365/eval_policy.py" --ckpt "$CKPT" --run "s2_2_${NAME}_${STEP}_plan_A" \
  --config "$REPO/configs/rc365/plan_eval_A.yaml" plan.mode=$MODE clients=12 ${OVERRIDES:-} \
  >> "$W/logs/affo55/eval_${NAME}_${STEP}.log" 2>&1
