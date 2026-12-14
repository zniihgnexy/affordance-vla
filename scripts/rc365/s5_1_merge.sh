#!/usr/bin/env bash
# AFFO-66 (S5-1, CPU, no GPU): fold the LoRA adapters of the 4000-step checkpoints of C0 (AFFO-20's R0, no plan: the same
# mixture, base checkpoint and 12000-step schedule as S2-2's F) and K-GT (s5_1_K_GT) into the weights, into new folders under
# $W/runs/rc365_category/s5_1_v1/merged, and link S2-2's merged F (the I-GT policy, read only). Nothing in the training runs is
# changed. Skips what exists.   RUNS="affo20_R0 s5_1_K_GT" STEPS="4000" narrow it.
#   bash scripts/rc365/s5_1_merge.sh
set -uo pipefail
W="${W:-/mnt/nas/xinyizheng/affordance_vla}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$W/runs/rc365_category/s5_1_v1/merged"
mkdir -p "$OUT"
for run in ${RUNS:-affo20_R0 s5_1_K_GT}; do
  for step in ${STEPS:-4000}; do
    ckpt="$W/runs/robocasa365_starvla/$run/checkpoints/steps_${step}_pytorch_model.pt"
    out="$OUT/${run}_merged_${step}"
    [ -e "$out/checkpoints/steps_${step}_pytorch_model.pt" ] && continue
    [ -e "$ckpt" ] || { echo "missing $ckpt"; continue; }
    /data/xinyizheng/envs/starvla/bin/python "$REPO/scripts/rc365/merge_lora_checkpoint.py" --ckpt "$ckpt" --out "$out"
  done
done
[ -e "$OUT/s2_2_F_merged_4000" ] || ln -s "$W/runs/affordance_module/s2_2_injection_v1/merged/s2_2_F_merged_4000" "$OUT/s2_2_F_merged_4000"
echo merges done
