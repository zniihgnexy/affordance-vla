#!/usr/bin/env bash
# AFFO-59 (S3-1) closed-loop evaluation of one plan-content level as ONE job for the shared GPU queue: scripts/rc365/eval_policy.py on
# configs/rc365/s3_1/eval.yaml (S2-2's condition: plan_eval_A, 8 tasks x the first 10 seeds, every episode given the true and the plan
# moved by 10 cm = 160 episodes; at most 12 simulator processes; the gripper pose is recorded). ONE closed-loop job at a time.
#   NAME  L1 | L2 | L3   STEP [4000]   OVERRIDES  key=value config overrides (L3: default plan.given=["true"])
# L1, L2: merged checkpoint of scripts/rc365/s3_1_merge.sh; L3 is S2-2's s2_2_F (same policy, here re-run for the pose only).
# Outputs: $W/runs/affordance_module/s3_1_content_v1/closed_loop/s3_1_${NAME}_${STEP}_plan_A/ (episodes.jsonl, states/, summary.json)
#   bash scripts/server/submit_queue_job.sh 164 s3_1_eval_L1 40000 1 "cards=0 1 2 3 5" -- env NAME=L1 bash $PWD/scripts/rc365/run_s3_1_eval_gpu.sh
set -uo pipefail
W="${W:-/mnt/nas/xinyizheng/affordance_vla}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
STARVLA="${STARVLA:-$W/repos/starVLA_rc365}"
NAME="${NAME:?NAME is required (L1, L2 or L3)}"; STEP="${STEP:-4000}"
# L3 = S2-2's route F, re-run only for the pose of the true-plan episodes (80 episodes): the YAML string "true" must be quoted
case "$NAME" in L3) TRAIN=s2_2_F; OVERRIDES="${OVERRIDES-plan.given=[\"true\"]}";; *) TRAIN="s3_1_$NAME";; esac
OUTROOT="$W/runs/affordance_module/s3_1_content_v1"
CKPT="$OUTROOT/merged/${TRAIN}_merged_${STEP}/checkpoints/steps_${STEP}_pytorch_model.pt"
source "$REPO/envs/server/robocasa365_env.sh"
export PYTHONPATH="$STARVLA:$REPO" HF_HUB_OFFLINE=1 EVAL_OUT_ROOT="$OUTROOT/closed_loop"
mkdir -p "$W/logs/affo59" "$EVAL_OUT_ROOT"
[ -e "$CKPT" ] || RUNS="$TRAIN" STEPS="$STEP" bash "$REPO/scripts/rc365/s3_1_merge.sh" > "$W/logs/affo59/merge_${TRAIN}_${STEP}.log" 2>&1
# shellcheck disable=SC2086
"$RC365_PYTHON" "$REPO/scripts/rc365/eval_policy.py" --ckpt "$CKPT" --run "s3_1_${NAME}_${STEP}_plan_A" \
  --config "$REPO/configs/rc365/s3_1/eval.yaml" ${OVERRIDES:-} >> "$W/logs/affo59/eval_${NAME}_${STEP}.log" 2>&1
