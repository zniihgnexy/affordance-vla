#!/usr/bin/env bash
# AFFO-20: one of the four 12000-step fine-tunes R0-R3 of the AFFO-16 base policy, ONE card, as a job for the shared GPU queue.
# Same launch as run_train_base_gpu.sh, through scripts/rc365/train_plan_launcher.py; the four runs differ only in their config
# (configs/rc365/plan_obedience/R{0,1,2,3}.yaml: plan interface, moved plans) and share base.yaml.
#   RUN [affo20_<config name>]  outputs: $W/runs/robocasa365_starvla/$RUN   CONFIG [configs/rc365/plan_obedience/R2.yaml]
#   BASE_CKPT [$W/runs/robocasa365_starvla/affo16_base_oft_lora/checkpoints/steps_48000_pytorch_model.pt]  where it starts
#   MAIN_PORT [accelerate default 29500; set another when two jobs start on one machine at once]
#   STEPS  SAVE  BATCH [16]  EXTRA (more starVLA key/value overrides)   RESUME [1]: a queue restart continues from the latest checkpoint
#   TRIAL=1: 300 steps, no intermediate checkpoint (measures peak memory and step time; use a RUN name that says so)
# Submit (never run directly), from the repo root:
#   bash scripts/server/submit_queue_job.sh 164 rc365_affo20_R2 40000 1 "cards=1 2 3 5 6 7" -- \
#       env RUN=affo20_R2 CONFIG=configs/rc365/plan_obedience/R2.yaml bash $PWD/scripts/rc365/run_train_plan_gpu.sh
# Output: $OUT/{config_source.yaml,config.yaml,dataset_statistics.json,checkpoints/,train.log,PEAK_MEMORY.txt,versions.txt}
set -uo pipefail
W="${W:-/mnt/nas/xinyizheng/affordance_vla}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
STARVLA="${STARVLA:-$W/repos/starVLA_rc365}"
PY_ENV="${PY_ENV:-/data/xinyizheng/envs/starvla}"
CONFIG="${CONFIG:-configs/rc365/plan_obedience/R2.yaml}"
RUN="${RUN:-affo20_$(basename "$CONFIG" .yaml)}"
BASE_CKPT="${BASE_CKPT:-$W/runs/robocasa365_starvla/affo16_base_oft_lora/checkpoints/steps_48000_pytorch_model.pt}"
BATCH="${BATCH:-16}"; RESUME="${RESUME:-1}"
OUT="$W/runs/robocasa365_starvla/$RUN"
if [ -e "$OUT" ] && [ "$RESUME" != 1 ]; then echo "$OUT exists; choose another RUN or RESUME=1" >&2; exit 1; fi
mkdir -p "$OUT"
STEPS_ARGS=""
[ -n "${STEPS:-}" ] && STEPS_ARGS="--trainer.max_train_steps $STEPS"
[ -n "${SAVE:-}" ] && STEPS_ARGS="$STEPS_ARGS --trainer.save_interval $SAVE"
if [ "${TRIAL:-0}" = 1 ]; then STEPS_ARGS="--trainer.max_train_steps 300 --trainer.save_interval 100000"; fi

overlay="$STARVLA/examples/simBenchmarks/AFFO20_rc365/train_files/data_registry"
mkdir -p "$overlay" && cp "$REPO/configs/rc365/data_registry_affo20/data_config.py" "$overlay/data_config.py"
# starVLA reads one flat YAML: resolve the `base:` chain here and keep the result with the run
"$PY_ENV/bin/python" - "$REPO" "$CONFIG" "$OUT/config_source.yaml" <<PY
import sys, yaml
sys.path.insert(0, sys.argv[1])
from affordance_vla.config import load_config, resolved
cfg = resolved(load_config(f"{sys.argv[1]}/{sys.argv[2]}"), sys.argv[2], [], sys.argv[1])
yaml.safe_dump(cfg, open(sys.argv[3], "w"), sort_keys=False)
PY
export WANDB_MODE=disabled HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONPATH="$STARVLA:$REPO"
export PATH="$PY_ENV/bin:$PATH"
cd "$STARVLA" || exit 1
echo "git: $(git -C "$REPO" rev-parse HEAD)  config=$CONFIG run=$RUN base=$BASE_CKPT steps=${STEPS:-config} trial=${TRIAL:-0}  $(date)" >> "$OUT/versions.txt"
{
  date; nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
  accelerate launch --config_file starVLA/config/deepseeds/deepspeed_zero2.yaml --num_processes 1 ${MAIN_PORT:+--main_process_port $MAIN_PORT} \
    "$REPO/scripts/rc365/train_plan_launcher.py" starVLA/training/train_starvla.py \
    --config_yaml "$OUT/config_source.yaml" \
    --framework.qwenvl.base_vlm "$W/models/Qwen3-VL-4B-Instruct" \
    --datasets.vla_data.data_root_dir "$W/data/robocasa365" \
    --datasets.vla_data.per_device_batch_size "$BATCH" \
    --trainer.pretrained_checkpoint "$BASE_CKPT" $STEPS_ARGS \
    --run_root_dir "$W/runs/robocasa365_starvla" --run_id "$RUN" ${EXTRA:-}
  echo "exit=$?"; date
} >> "$OUT/train.log" 2>&1
grep -a "PEAK_MEMORY" "$OUT/train.log" | tail -1 > "$OUT/PEAK_MEMORY.txt" || echo "no PEAK_MEMORY line (see train.log)" > "$OUT/PEAK_MEMORY.txt"
