#!/usr/bin/env bash
# Fetch RoboCasa365 LeRobot demo bundles on the server (CPU + network, no GPU): the one download entrypoint.
# Reads the Box links of RoboCasa's box_links_ds.json, prints sizes first, downloads resumable (curl -C -), <= 4 at once,
# skips bundles that already exist, refuses if the NAS would drop below 10 % free. Logic: affordance_vla/data/rc365_fetch.py.
#
# Usage on the server:
#   bash scripts/data/fetch_robocasa365.sh [--dry-run] [--split target|pretrain|all] [--source human|mg|all]
#        [--category atomic|composite|all] [--max-gb N] [--jobs N] [--manifest FILE] [TASK ...]
#   bash scripts/data/fetch_robocasa365.sh --all [--dry-run]       # everything: both splits, human + MimicGen
#   bash scripts/data/fetch_robocasa365.sh list --all              # sizes only, nothing downloaded
# Defaults: split target, source human, tasks CoffeeSetupMug OpenDrawer TurnOffStove (1.4 GB; the earlier behaviour).
# Output: $W/data/robocasa365/v1.0/<split>/<category>/<Task>/<date>[/mg/demo/<stamp>]/lerobot
# Resume after an interruption: run the same command again. Background: nohup bash <this> --all > $W/logs/... 2>&1 &
set -euo pipefail
REPO_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
# shellcheck disable=SC1091
source "$REPO_DIR/envs/server/robocasa365_env.sh"
ACTION=fetch; ARGS=(); TASKS=(); DRY=0
[ "${1:-}" = list ] && { ACTION=list; shift; }
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1; ARGS+=("$1"); shift;;
    --all) ARGS+=("$1"); shift;;
    --split|--source|--category|--max-gb|--jobs|--manifest|--min-free-frac) ARGS+=("$1" "$2"); shift 2;;
    --*) echo "unknown option $1" >&2; exit 2;;
    *) TASKS+=("$1"); shift;;
  esac
done
case " ${ARGS[*]:-} " in *" --all "*) ;; *) [ ${#TASKS[@]} -gt 0 ] || TASKS=(CoffeeSetupMug OpenDrawer TurnOffStove);; esac
mkdir -p "$W/logs"
cd "$REPO_DIR"
PYTHONPATH="$REPO_DIR" "$RC365_PYTHON" -m affordance_vla.data.rc365_fetch "$ACTION" ${TASKS[@]+"${TASKS[@]}"} ${ARGS[@]+"${ARGS[@]}"} \
  2> >(grep -v "WARNING" >&2)
