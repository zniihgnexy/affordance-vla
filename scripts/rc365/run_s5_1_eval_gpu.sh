#!/usr/bin/env bash
# AFFO-66 (S5-1): one group of the S5-1 evaluation (scripts/rc365/s5_1_eval.py) as ONE job for the shared GPU queue: a policy
# server on the queue's card and at most 12 CPU simulator clients. Restartable: finished episodes are skipped.
#   GROUP  C0 | I-GT | K-GT | K-Pred (the checkpoint and cells are those of configs/rc365/s5_1/eval.yaml)
#   OUT    output folder [$W/runs/rc365_category/s5_1_v1/eval/$GROUP]; an existing folder is continued
#   CELLS  [the group's cells] comma-separated cell labels, e.g. "M_tall_thin"
#   OVERRIDES  key=value overrides of eval.yaml, e.g. "episodes=4"
# Submit (never run directly), from the repo root, after looking at /home/xinyizheng/vid_tokenizer/queue/status.tsv for other
# closed-loop jobs (AFFO-66 runs one at a time):
#   bash scripts/server/submit_queue_job.sh 164 s5_1_eval_K-GT 40000 1 "cards=0 1 2 3" -- \
#       env GROUP=K-GT bash $PWD/scripts/rc365/run_s5_1_eval_gpu.sh
set -uo pipefail
W="${W:-/mnt/nas/xinyizheng/affordance_vla}"
STARVLA="${STARVLA:-$W/repos/starVLA_rc365}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
GROUP="${GROUP:?GROUP is required (C0, I-GT, K-GT or K-Pred)}"
OUT="${OUT:-$W/runs/rc365_category/s5_1_v1/eval/$GROUP}"
mkdir -p "$OUT"
source "$REPO/envs/server/robocasa365_env.sh"      # RC365_PYTHON, MUJOCO_GL=osmesa, NUMBA_OPT=0
export PYTHONPATH="$STARVLA:$REPO" HF_HUB_OFFLINE=1
# shellcheck disable=SC2086
"$RC365_PYTHON" "$REPO/scripts/rc365/s5_1_eval.py" --group "$GROUP" --out "$OUT" ${CELLS:+--cells "$CELLS"} ${OVERRIDES:-} >> "$OUT/eval.log" 2>&1
