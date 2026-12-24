#!/usr/bin/env bash
# S7-2 (AFFO-90): checksums of the inputs this task must not change (server, CPU only, read-only).
#   bash scripts/affordance/s7_2_checksums.sh <out.txt>      writes one line per group: sha256 of the sorted file hashes, file count
# Run before the registered run and again after it; the two files must be identical.
set -euo pipefail
W="${W:-/mnt/nas/xinyizheng/affordance_vla}"
out="${1:?usage: s7_2_checksums.sh <out.txt>}"
[ -e "$out" ] && { echo "$out exists; use a new name" >&2; exit 1; }
group() {  # name, directory, find pattern
  local n files
  files=$(find "$2" -type f -name "$3" | sort)
  n=$(echo "$files" | grep -c . || true)
  echo "$1 $(echo "$files" | xargs -r -P 8 -n 50 sha256sum | sort -k2 | sha256sum | cut -d' ' -f1) files=$n" >> "$out"
}
DEMO=$(find "$W/data/robocasa365" -maxdepth 6 -type d -path "*CoffeeSetupMug*" -name pretrain 2>/dev/null | head -1 || true)
S41="$W/runs/rc365_category/s4_1_v1"
group s4_1_labels_mug "$S41/labels/CoffeeSetupMug" "category_event.npz"
group s4_1_bundle_ab_meta "$S41/counterfactual/lerobot_ab/CoffeeSetupMug/lerobot/meta" "*"
group s4_1_bundle_ab_data "$S41/counterfactual/lerobot_ab/CoffeeSetupMug/lerobot/data" "*.parquet"
group s4_1_samples_records "$S41/counterfactual/samples/CoffeeSetupMug" "record.json"
group s4_1_models "$S41/model" "*.npz"
group affo81_rim_attempts "$W/runs/affordance_map_report/rim_v1/attempts" "*.json"
group affo81_rim_config "$W/runs/affordance_map_report/rim_v1" "config.json"
group s5_1_plans_kgt "$W/runs/rc365_category/s5_1_v1/plans_kgt/CoffeeSetupMug" "*.npz"
for d in $(find "$W/data/robocasa365" -maxdepth 8 -type d -path "*CoffeeSetupMug*" -name meta | head -3); do
  group "demo_meta_$(echo "$d" | md5sum | cut -c1-6)" "$d" "*"
done
cat "$out"
