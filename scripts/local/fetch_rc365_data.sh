#!/usr/bin/env bash
# Fetch RoboCasa365 demonstrations for the 8 tasks of Pipeline v4 steps 0-1 onto this Mac, straight from the official
# links (the server's link to this Mac is ~150 kB/s). Same downloader as the server (affordance_vla/data/rc365_fetch.py):
# sizes first, resumable (curl -C -), skips bundles that exist, writes to RC365_DATA (git-ignored).
#   bash scripts/local/fetch_rc365_data.sh [--dry-run] [--max-total-gb 30]
# 1. pretrain human demonstrations of the 8 tasks (about 100 episodes each);
# 2. target human demonstrations of the same tasks, only if the Mac's total footprint (assets + code + demonstrations; the shared simulator env is not counted)
#    stays within --max-total-gb (default 30); otherwise they are skipped and the script says so.
# Run it in the background with nohup if the network is slow; a sleeping Mac only pauses it, run it again to resume.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
# shellcheck disable=SC1091
source "$REPO/envs/local/rc365_env.sh"
[ -n "${RC365_PYTHON:-}" ] || { echo "no simulator env; run: bash envs/local/setup_sim_env.sh" >&2; exit 1; }
DRY=(); MAX_TOTAL=30
while [ $# -gt 0 ]; do
  case "$1" in --dry-run) DRY=(--dry-run); shift;; --max-total-gb) MAX_TOTAL="$2"; shift 2;; *) echo "unknown option $1" >&2; exit 2;; esac
done
TASKS=(CoffeeSetupMug PickPlaceCounterToCabinet PickPlaceCounterToStove PickPlaceSinkToCounter OpenDrawer OpenCabinet TurnOffStove TurnOnSinkFaucet)
export RC365_LINKS="$RC365_HOME/robocasa365/robocasa/models/assets/box_links/box_links_ds.json"
fetch() {  # fetch <split> [--max-gb N]
  local split="$1"; shift
  PYTHONPATH="$REPO" "$RC365_PYTHON" -m affordance_vla.data.rc365_fetch fetch --split "$split" --source human --jobs 3 \
    --root "$RC365_DATA" --min-free-frac 0.05 --manifest "$RC365_DATA/manifest_${split}_human.json" ${DRY[@]+"${DRY[@]}"} "$@" "${TASKS[@]}" \
    2> >(grep -v WARNING >&2)
}
used_gb() { du -sk "$RC365_HOME" "$RC365_DATA" 2> /dev/null | awk '{s += $1} END {printf "%.1f", s / 1e6}'; }

echo "== pretrain human demonstrations (footprint now $(used_gb) GB)"
fetch pretrain
room=$(awk -v m="$MAX_TOTAL" -v u="$(used_gb)" 'BEGIN {printf "%.1f", m - u}')
echo "== target human demonstrations: room under the ${MAX_TOTAL} GB limit is ${room} GB"
fetch target --max-gb "$room" || echo "target demonstrations skipped (over the ${MAX_TOTAL} GB limit, or not downloaded)"
echo "footprint (assets + code + demonstrations; the shared simulator env is not counted): $(used_gb) GB"
