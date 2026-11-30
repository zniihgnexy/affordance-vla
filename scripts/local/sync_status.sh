#!/usr/bin/env bash
# Read-only: Mac clone, GitHub and server on the same main? uncommitted changes on both sides? unmerged agent/* branches?
#   bash scripts/local/sync_status.sh [--json]
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
# shellcheck disable=SC1091
source "$REPO/envs/local/sim_env.sh"
exec "$SIM_PYTHON" "$REPO/scripts/local/sync_status.py" "$@"
