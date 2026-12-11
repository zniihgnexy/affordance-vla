#!/usr/bin/env bash
# AFFO-66 (S5-1): CPU-only helper, NOT a GPU job. Waits until a queue job is no longer pending or running, then submits the next S5-1
# closed-loop evaluation to the shared GPU queue, so that the evaluations run one at a time without anyone polling.
#   bash scripts/rc365/s5_1_submit_after.sh <previous job file, e.g. 164_s5_1_eval_C0.sh> <group> [cells]
# Run it with `setsid nohup ... &`; the log is next to the evaluation. The submit command is the one in run_s5_1_eval_gpu.sh.
set -uo pipefail
PREV="${1:?previous queue job file name}"
GROUP="${2:?group}"
CELLS="${3:-}"
Q=/home/xinyizheng/vid_tokenizer/queue
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
while [ -e "$Q/pending/$PREV" ] || [ -e "$Q/running/$PREV" ]; do sleep 30; done
echo "$(date '+%F %T') $PREV left the queue; submitting the $GROUP evaluation"
cd "$REPO"
bash scripts/server/submit_queue_job.sh 164 "s5_1_eval_${GROUP//-/_}" 24000 1 "cards=2 3 5 6 7" -- \
    env GROUP="$GROUP" ${CELLS:+CELLS="$CELLS"} bash "$REPO/scripts/rc365/run_s5_1_eval_gpu.sh"
