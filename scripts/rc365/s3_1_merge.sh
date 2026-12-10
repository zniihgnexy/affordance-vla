#!/usr/bin/env bash
# AFFO-59 (S3-1, CPU, no GPU): fold the LoRA adapters of the 2000 and 4000-step checkpoints of s3_1_L1 and s3_1_L2 into the
# weights, into new folders under $W/runs/affordance_module/s3_1_content_v1/merged, and link S2-2's merged L3 (s2_2_F, read only)
# next to them so that one folder holds the three levels. Nothing in the training runs is changed. Skips what exists.
# RUNS="s3_1_L1 ..." STEPS="2000 4000" narrow it.
#   bash scripts/rc365/s3_1_merge.sh
set -uo pipefail
W="${W:-/mnt/nas/xinyizheng/affordance_vla}"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
OUT="$W/runs/affordance_module/s3_1_content_v1/merged"
mkdir -p "$OUT"
for run in ${RUNS:-s3_1_L1 s3_1_L2}; do
  for step in ${STEPS:-2000 4000}; do
    ckpt="$W/runs/robocasa365_starvla/$run/checkpoints/steps_${step}_pytorch_model.pt"
    out="$OUT/${run}_merged_${step}"
    [ -e "$out/checkpoints/steps_${step}_pytorch_model.pt" ] && continue
    [ -e "$ckpt" ] || { echo "missing $ckpt"; continue; }
    /data/xinyizheng/envs/starvla/bin/python "$REPO/scripts/rc365/merge_lora_checkpoint.py" --ckpt "$ckpt" --out "$out"
  done
done
for step in 2000 4000; do   # L3 is S2-2's route F: the same folder, linked
  [ -e "$OUT/s2_2_F_merged_${step}" ] || ln -s "$W/runs/affordance_module/s2_2_injection_v1/merged/s2_2_F_merged_${step}" "$OUT/s2_2_F_merged_${step}"
done
echo merges done
