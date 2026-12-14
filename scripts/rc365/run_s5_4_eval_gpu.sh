#!/usr/bin/env bash
# AFFO-73 (S5-4): one group of the S5-4 evaluation (scripts/rc365/s5_1_eval.py with configs/rc365/s5_4/eval.yaml) as ONE job for the
# shared GPU queue: a policy server on the queue's card and at most 12 CPU simulator clients. Restartable.
#   GROUP  K-Pred-Reg (the others of eval.yaml are AFFO-66's and are not rerun)
#   OUT    output folder [$W/runs/rc365_category/s5_4_v1/eval/$GROUP]
#   CELLS  [the group's cells] comma-separated, e.g. "M_tall_thin"
#   OVERRIDES  key=value overrides of eval.yaml, e.g. "episodes=4"
# Needs the plan files first: python scripts/affordance/s5_4_predict_plans.py --record-source category_reg
# Submit (never run directly), from the repo root, after looking at /home/xinyizheng/vid_tokenizer/queue/status.tsv:
#   bash scripts/server/submit_queue_job.sh 164 s5_4_eval_K-Pred-Reg_M_tall_thin 40000 1 "cards=0 1 2 3" -- \
#       env GROUP=K-Pred-Reg CELLS=M_tall_thin bash $PWD/scripts/rc365/run_s5_4_eval_gpu.sh
set -uo pipefail
W="${W:-/mnt/nas/xinyizheng/affordance_vla}"
STARVLA="${STARVLA:-$W/repos/starVLA_rc365}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
GROUP="${GROUP:?GROUP is required (K-Pred-Reg)}"
OUT="${OUT:-$W/runs/rc365_category/s5_4_v1/eval/$GROUP}"
mkdir -p "$OUT"
source "$REPO/envs/server/robocasa365_env.sh"
export PYTHONPATH="$STARVLA:$REPO" HF_HUB_OFFLINE=1
# shellcheck disable=SC2086
"$RC365_PYTHON" "$REPO/scripts/rc365/s5_1_eval.py" --config "$REPO/configs/rc365/s5_4/eval.yaml" --group "$GROUP" --out "$OUT" ${CELLS:+--cells "$CELLS"} ${OVERRIDES:-} >> "$OUT/eval.log" 2>&1
