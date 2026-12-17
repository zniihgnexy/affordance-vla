#!/usr/bin/env bash
# S6-1 (AFFO-82): every number of the record from the stored files, in one command. Run on the server from the repo root.
#   bash scripts/affordance/s6_1_run_all.sh            # steps 2-8 (CPU, numpy only, about 2 minutes)
#   bash scripts/affordance/s6_1_run_all.sh --dump     # also step 1: the mug geometry of the 120 frames (simulator, CPU, about 40 minutes)
set -euo pipefail
export W="${W:-/mnt/nas/xinyizheng/affordance_vla}" PYTHONPATH="$PWD"
AV="${AV:-/data/xinyizheng/envs/affordance-vla/bin/python}"
C="$W/runs/rc365_category"; R="$C/s6_1_v1"; B="$C/s5_bench_v1"
if [ "${1:-}" = "--dump" ]; then
  source envs/server/robocasa365_env.sh
  "$RC365_PYTHON" scripts/affordance/s6_1_dump_geometry.py
fi
$AV scripts/affordance/s6_1_audit.py --run "$R"                     # distance of the old truth point to the handle, per frame
$AV scripts/affordance/s6_1_new_truth.py --run "$R" --bench "$B"    # benchmark_truth_v2/ (old files untouched)
$AV scripts/affordance/s6_1_rescore.py --run "$R" --bench "$B"      # offline scores, old truth against v2 truth
$AV scripts/affordance/s6_1_affected.py --run "$R"                  # K-GT closed-loop plans and S4-1 training labels: counts only
$AV scripts/affordance/s6_1_pick_v2.py --run "$R"                   # k_pred_pick per cell, old and v2 truth (add --apply to write the two summary files)
$AV scripts/affordance/s6_1_figures.py --run "$R"                   # report/media/s6_1_truth_audit/
$AV scripts/affordance/s6_1_verify_old.py --run "$R" --bench "$B"   # old truth and old results unchanged
