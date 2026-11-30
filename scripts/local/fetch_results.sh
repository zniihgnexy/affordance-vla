#!/usr/bin/env bash
# Pull the server's small results into runs/ on the Mac (rules: configs/local/fetch_results.yaml).
#   bash scripts/local/fetch_results.sh --dry-run
#   bash scripts/local/fetch_results.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
# shellcheck disable=SC1091
source "$REPO/envs/local/sim_env.sh"
exec "$SIM_PYTHON" "$REPO/scripts/local/fetch_results.py" "$@"
