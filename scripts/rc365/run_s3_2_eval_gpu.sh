#!/usr/bin/env bash
# S3-2 closed loop, step 3 as ONE job for the shared GPU queue: FiLM F at 4000 steps (AFFO-55) on AFFO-20's plan_eval_A (8 tasks,
# the first 10 episode seeds), the plan made from the learned map's record (configs/rc365/s3_2/closed_loop_pred.yaml), 80 episodes.
# At most 12 simulator processes; one closed-loop job at a time on this server (S3-1 runs some too).
#   OVERRIDES  key=value config overrides, e.g. "episodes=1 tasks=[OpenDrawer]" for a smoke test; RUN  output name
#   bash scripts/server/submit_queue_job.sh 164 s3_2_eval 40000 1 "cards=0 1 2 3 5 6 7" -- bash $PWD/scripts/rc365/run_s3_2_eval_gpu.sh
# Output: $W/runs/affordance_module/s3_2_end_to_end_v1/closed_loop/${RUN}/ (episodes.jsonl, states/, videos/, summary.json)
set -uo pipefail
W="${W:-/mnt/nas/xinyizheng/affordance_vla}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
STARVLA="${STARVLA:-$W/repos/starVLA_rc365}"
RUN="${RUN:-s3_2_F_4000_pred_plan}"
CKPT="$W/runs/affordance_module/s2_2_injection_v1/merged/s2_2_F_merged_4000/checkpoints/steps_4000_pytorch_model.pt"
[ -e "$CKPT" ] || { echo "no checkpoint $CKPT" >&2; exit 1; }
source "$REPO/envs/server/robocasa365_env.sh"
export PYTHONPATH="$STARVLA:$REPO" HF_HUB_OFFLINE=1 EVAL_OUT_ROOT="$W/runs/affordance_module/s3_2_end_to_end_v1/closed_loop"
mkdir -p "$W/logs/affo60" "$EVAL_OUT_ROOT"
# shellcheck disable=SC2086
"$RC365_PYTHON" "$REPO/scripts/rc365/eval_policy.py" --ckpt "$CKPT" --run "$RUN" \
  --config "$REPO/configs/rc365/s3_2/closed_loop_pred.yaml" clients=12 ${OVERRIDES:-} >> "$W/logs/affo60/eval_${RUN}.log" 2>&1
