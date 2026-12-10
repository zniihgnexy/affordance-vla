#!/usr/bin/env bash
# AFFO-20 evaluation of one trained model (R0-R3) as ONE job for the shared GPU queue: fold the adapters in (CPU, once),
# then (1) condition A with the true and the moved plan and (2) condition B with the true plan, each with its own policy
# server and many simulator clients (scripts/rc365/eval_policy.py, configs/rc365/plan_eval_*.yaml). Restartable.
#   TRAIN  the run, e.g. affo20_R2 ($W/runs/robocasa365_starvla/$TRAIN)   STEP [12000]   MODE  A | D | none (R0)
#   RUN_TAG  [empty] output name becomes ${TRAIN}${RUN_TAG}_plan_* (a smoke test must not share a directory with the real run)
#   OVERRIDES  key=value config overrides, space separated, e.g. "episodes=2 clients=4" (a smoke test)
# Outputs: $W/runs/robocasa365_eval/${TRAIN}_plan_{A,B}/ (episodes.jsonl with `plan`, states/, videos/, summary.json)
#   bash scripts/server/submit_queue_job.sh 164 rc365_affo20_eval_R2 40000 1 "cards=1 2 3 5 6 7" -- \
#       env TRAIN=affo20_R2 MODE=A bash $PWD/scripts/rc365/run_eval_plan_gpu.sh
set -uo pipefail
W="${W:-/mnt/nas/xinyizheng/affordance_vla}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
STARVLA="${STARVLA:-$W/repos/starVLA_rc365}"
TRAIN="${TRAIN:?TRAIN is required}"; STEP="${STEP:-12000}"; MODE="${MODE:?MODE is required (A, D or none)}"
RUN="${TRAIN}${RUN_TAG:-}"
RUNDIR="$W/runs/robocasa365_starvla/$TRAIN"
MERGED="$W/runs/robocasa365_starvla/${TRAIN}_merged_$STEP"
CKPT="$MERGED/checkpoints/steps_${STEP}_pytorch_model.pt"
source "$REPO/envs/server/robocasa365_env.sh"
export PYTHONPATH="$STARVLA:$REPO" HF_HUB_OFFLINE=1
mkdir -p "$W/logs/affo20"
if [ ! -e "$CKPT" ]; then
  /data/xinyizheng/envs/starvla/bin/python "$REPO/scripts/rc365/merge_lora_checkpoint.py" \
    --ckpt "$RUNDIR/checkpoints/steps_${STEP}_pytorch_model.pt" --out "$MERGED" > "$W/logs/affo20/merge_$TRAIN.log" 2>&1
fi
A_CONFIG=configs/rc365/plan_eval_A.yaml; [ "$MODE" = none ] && A_CONFIG=configs/rc365/plan_eval_A_r0.yaml
# shellcheck disable=SC2086
"$RC365_PYTHON" "$REPO/scripts/rc365/eval_policy.py" --ckpt "$CKPT" --run "${RUN}_plan_A" --config "$REPO/$A_CONFIG" \
  plan.mode=$MODE ${OVERRIDES:-} >> "$W/logs/affo20/eval_${RUN}_A.log" 2>&1
# shellcheck disable=SC2086
"$RC365_PYTHON" "$REPO/scripts/rc365/eval_policy.py" --ckpt "$CKPT" --run "${RUN}_plan_B" \
  --config "$REPO/configs/rc365/plan_eval_B.yaml" plan.mode=$MODE ${OVERRIDES:-} >> "$W/logs/affo20/eval_${RUN}_B.log" 2>&1
