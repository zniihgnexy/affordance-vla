#!/usr/bin/env bash
# Fetch RoboCasa365 PRETRAIN-split demo bundles (AFFO-16 command, kept as is). Now a thin wrapper of the one download
# entrypoint scripts/data/fetch_robocasa365.sh. Never touches the target split.
#
# Usage on the server:  bash scripts/rc365/fetch_pretrain_demos.sh --source mg|human [--dry-run] [--max-gb N] [TASK ...]
# Default tasks: the eight atomic tasks of AFFO-16. --max-gb (default 100): stop before downloading if the sum is larger.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SOURCE=""; ARGS=(); TASKS=(); MAXGB=100
while [ $# -gt 0 ]; do
  case "$1" in
    --source) SOURCE="$2"; shift 2;;
    --max-gb) MAXGB="$2"; shift 2;;
    --dry-run) ARGS+=("$1"); shift;;
    *) TASKS+=("$1"); shift;;
  esac
done
[ "$SOURCE" = mg ] || [ "$SOURCE" = human ] || { echo "--source mg|human is required" >&2; exit 2; }
[ ${#TASKS[@]} -gt 0 ] || TASKS=(CoffeeSetupMug PickPlaceCounterToCabinet PickPlaceCounterToStove PickPlaceSinkToCounter OpenDrawer OpenCabinet TurnOffStove TurnOnSinkFaucet)
exec bash "$HERE/../data/fetch_robocasa365.sh" --split pretrain --source "$SOURCE" --max-gb "$MAXGB" "${ARGS[@]}" "${TASKS[@]}"
