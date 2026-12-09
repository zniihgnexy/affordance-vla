#!/usr/bin/env bash
# AFFO-62 (S4-0): the S4-0 evaluation (scripts/rc365/s4_0_eval.py) as ONE job for the shared GPU queue: a policy server on the
# queue's card and at most 12 CPU simulator clients. Restartable: finished episodes are skipped.
#   CKPT   steps_N_pytorch_model.pt of the merged AFFO-16 checkpoint
#   OUT    output folder [$W/runs/rc365_category/s4_0_v1/eval]; an existing folder is continued
#   CELLS  [all] comma-separated cell labels, e.g. "M_seen,M_tall_thin"
#   OVERRIDES  key=value overrides of configs/rc365/s4_0/eval.yaml, e.g. "episodes=10"
# Submit (never run directly), from the repo root, after looking at /home/xinyizheng/vid_tokenizer/queue/status.tsv for other
# closed-loop jobs (AFFO-62 runs one at a time):
#   bash scripts/server/submit_queue_job.sh 164 s4_0_eval 40000 1 "cards=0" -- \
#       env CKPT=<merged ckpt> bash $PWD/scripts/rc365/run_s4_0_eval_gpu.sh
set -uo pipefail
W="${W:-/mnt/nas/xinyizheng/affordance_vla}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
STARVLA="${STARVLA:-$W/repos/starVLA_rc365}"
CKPT="${CKPT:?CKPT is required}"
OUT="${OUT:-$W/runs/rc365_category/s4_0_v1/eval}"
mkdir -p "$OUT"
source "$REPO/envs/server/robocasa365_env.sh"      # RC365_PYTHON, MUJOCO_GL=osmesa, NUMBA_OPT=0
export PYTHONPATH="$STARVLA:$REPO" HF_HUB_OFFLINE=1
# shellcheck disable=SC2086
"$RC365_PYTHON" "$REPO/scripts/rc365/s4_0_eval.py" --ckpt "$CKPT" --out "$OUT" ${CELLS:+--cells "$CELLS"} ${OVERRIDES:-} >> "$OUT/eval.log" 2>&1
