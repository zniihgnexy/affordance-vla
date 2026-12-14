#!/usr/bin/env bash
# AFFO-55 (CPU, no GPU): fold the LoRA adapters of the 2000 and 4000-step checkpoints of R2, R3 (AFFO-20) and F, M (S2-2)
# into the weights, into new folders under $W/runs/affordance_module/s2_2_injection_v1/merged. Nothing in the training
# runs is changed. Skips what exists. RUNS="affo20_R2 ..." STEPS="2000 4000" narrow it.
#   bash scripts/rc365/s2_2_merge.sh
set -uo pipefail
W="${W:-/mnt/nas/xinyizheng/affordance_vla}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
for run in ${RUNS:-affo20_R2 affo20_R3 s2_2_F s2_2_M}; do
  for step in ${STEPS:-2000 4000}; do
    ckpt="$W/runs/robocasa365_starvla/$run/checkpoints/steps_${step}_pytorch_model.pt"
    out="$W/runs/affordance_module/s2_2_injection_v1/merged/${run}_merged_${step}"
    [ -e "$out/checkpoints/steps_${step}_pytorch_model.pt" ] && continue
    [ -e "$ckpt" ] || { echo "missing $ckpt"; continue; }
    /data/xinyizheng/envs/starvla/bin/python "$REPO/scripts/rc365/merge_lora_checkpoint.py" --ckpt "$ckpt" --out "$out"
  done
done
echo merges done
