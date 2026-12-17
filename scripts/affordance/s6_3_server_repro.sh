#!/usr/bin/env bash
# AFFO-85 (S6-3): re-derive reported S5 numbers with the integration branch's code from the NAS inputs (server, CPU only, no GPU).
# Writes only into a new folder $W/runs/rc365_category/s6_3_repro/ (the old runs are read, never written) and compares byte by byte
# with what the original runs stored (a byte difference is printed, not fatal). Run from the repository root.
#
#   bash scripts/affordance/s6_3_server_repro.sh        # about 10 min on one core, S4-1 transfer check included
set -euo pipefail
export W="${W:-/mnt/nas/xinyizheng/affordance_vla}" PYTHONPATH="$PWD"
RC="$W/runs/rc365_category"
R="$RC/s6_3_repro"
mkdir "$R"   # fails if a previous reproduction is there: use a new folder name instead of overwriting
BENCH="$RC/s5_bench_v1"
OLD="$RC/s5_2_reg_v1"

source envs/server/project_env.sh
# 1. S5-2 (AFFO-71): route B and the round trip on the 120 benchmark frames, then the scoring script
for mode in b_geo b_oracle; do
  python scripts/affordance/s5_2_register.py --mode "$mode" --root "$BENCH" --frames frames --out "$R/s5_2/preds/$mode"
done
python scripts/affordance/s5_bench_roundtrip.py --root "$BENCH" --frames frames --out "$R/s5_2/preds/roundtrip"
for m in b_geo b_oracle roundtrip; do
  n=0; bad=0
  for f in "$OLD/preds/$m"/*_[0-9][0-9][0-9].json; do
    n=$((n + 1)); cmp -s "$f" "$R/s5_2/preds/$m/$(basename "$f")" || bad=$((bad + 1))
  done
  echo "prediction files $m: $n compared, $bad differ"
done
# the S3-2 head's predictions (a GPU job in AFFO-71) are the stored ones
python scripts/affordance/s5_bench_score.py --root "$BENCH" --cells M_seen M_tall_thin --reference s32 --out "$R/s5_2/scores" \
  --method "s32=$OLD/preds/s32" --method "b_geo=$R/s5_2/preds/b_geo" --method "b_oracle=$R/s5_2/preds/b_oracle" \
  --method "roundtrip=$R/s5_2/preds/roundtrip"
cmp "$OLD/scores/scores.json" "$R/s5_2/scores/scores.json" && echo "S5-2 scores.json: byte-identical to the stored one" || echo "S5-2 scores.json: DIFFERS"

# 2. S5-1 (AFFO-66) and S5-4 (AFFO-73): the tables from the stored closed-loop episode records
python scripts/rc365/s5_1_report.py --eval "$RC/s5_1_v1/eval" --out "$R/s5_1_report"
python scripts/rc365/s5_4_report.py --out "$R/s5_4_report"
for pair in "s5_1_v1/eval:s5_1_report" "s5_4_v1/eval:s5_4_report"; do
  old="$RC/${pair%%:*}/summary.json"; new="$R/${pair##*:}/summary.json"
  cmp "$old" "$new" && echo "${pair##*:}/summary.json: byte-identical to the stored one" || echo "${pair##*:}/summary.json: DIFFERS"
done

# 3. S4-1 (AFFO-63): the mug transfer check (0.944 landing, 12.0 deg closing axis); the model is the stored one (linked, not rebuilt)
mkdir -p "$R/s4_1_v1"
ln -s "$RC/s4_1_v1/model" "$R/s4_1_v1/model"
source envs/server/robocasa365_env.sh
"$RC365_PYTHON" scripts/affordance/s4_1_transfer_check.py --config configs/affordance/s4_1_category.yaml \
  --set out=runs/rc365_category/s6_3_repro/s4_1_v1 --platform mug
cmp "$RC/s4_1_v1/transfer/mug_handle_target_check.json" "$R/s4_1_v1/transfer/mug_handle_target_check.json" \
  && echo "mug_handle_target_check.json: byte-identical to the stored one" || echo "mug_handle_target_check.json: DIFFERS"
