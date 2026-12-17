#!/usr/bin/env bash
# AFFO-83 (S6-2): one group of the S6-2 evaluation (scripts/rc365/s5_1_eval.py with configs/rc365/s6_2/eval.yaml) as ONE job for the
# shared GPU queue: a policy server on the queue's card and at most 12 CPU simulator clients. Restartable: finished episodes are skipped,
# so a short trial (OVERRIDES="episodes=2") into the same OUT is kept and the full run continues after it.
#   GROUP  K-GT-Dwrong | K-GT-Dnone (K-GT is AFFO-66's and is not rerun)
#   OUT    output folder [$W/runs/rc365_category/s6_2_v1/eval/$GROUP]
#   CELLS  [the group's cells] comma-separated, e.g. "M_seen"
#   OVERRIDES  key=value overrides of eval.yaml, e.g. "episodes=2"
# Submit (never run directly), from the repo root, after looking at /home/xinyizheng/vid_tokenizer/queue/status.tsv:
#   bash scripts/server/submit_queue_job.sh 164 s6_2_eval_K-GT-Dwrong 40000 1 "cards=0 1 2 3" -- \
#       env GROUP=K-GT-Dwrong bash $PWD/scripts/rc365/run_s6_2_eval_gpu.sh
set -uo pipefail
W="${W:-/mnt/nas/xinyizheng/affordance_vla}"
STARVLA="${STARVLA:-$W/repos/starVLA_rc365}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
GROUP="${GROUP:?GROUP is required (K-GT-Dwrong or K-GT-Dnone)}"
OUT="${OUT:-$W/runs/rc365_category/s6_2_v1/eval/$GROUP}"
mkdir -p "$OUT"
source "$REPO/envs/server/robocasa365_env.sh"
export PYTHONPATH="$STARVLA:$REPO" HF_HUB_OFFLINE=1
# shellcheck disable=SC2086
"$RC365_PYTHON" "$REPO/scripts/rc365/s5_1_eval.py" --config "$REPO/configs/rc365/s6_2/eval.yaml" --group "$GROUP" --out "$OUT" ${CELLS:+--cells "$CELLS"} ${OVERRIDES:-} >> "$OUT/eval.log" 2>&1
