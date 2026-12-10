#!/usr/bin/env bash
# AFFO-53 Q7 (CPU, no GPU): fold the LoRA adapters of the 4k and 8k checkpoints of AFFO-20's R1, R2, R3 into the weights,
# into new folders under $W/runs/affordance_module/s1_2_diag_v1/merged (the 12k ones are AFFO-20's merged folders).
#   bash scripts/rc365/s1_2_q7_merge.sh
set -uo pipefail
W="${W:-/mnt/nas/xinyizheng/affordance_vla}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
for run in affo20_R2 affo20_R1 affo20_R3; do
  for step in 4000 8000; do
    out="$W/runs/affordance_module/s1_2_diag_v1/merged/${run}_merged_${step}"
    [ -e "$out/checkpoints/steps_${step}_pytorch_model.pt" ] && continue
    /data/xinyizheng/envs/starvla/bin/python "$REPO/scripts/rc365/merge_lora_checkpoint.py" \
      --ckpt "$W/runs/robocasa365_starvla/$run/checkpoints/steps_${step}_pytorch_model.pt" --out "$out"
  done
done
echo merges done
