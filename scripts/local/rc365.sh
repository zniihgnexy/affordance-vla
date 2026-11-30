#!/usr/bin/env bash
# The local RoboCasa365 simulator (scripts/local/rc365.py) in the simulator env affordance-vla-sim; the window runs under mjpython.
#   bash scripts/local/rc365.sh list-demos
#   bash scripts/local/rc365.sh demo   --task TurnOffStove --episode 0 --labels      # MuJoCo window, labels drawn
#   bash scripts/local/rc365.sh shot   --task TurnOffStove --episode 0 --out still.png   # a still, no window
#   bash scripts/local/rc365.sh check-labels --task TurnOffStove --episode 0        # Mac labels vs the server's
#   bash scripts/local/rc365.sh check-render --task TurnOffStove --episode 0        # rendered state vs recorded video
# Setup once: bash envs/local/setup_sim_env.sh, bash envs/local/setup_rc365_assets.sh, bash scripts/local/fetch_rc365_data.sh
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
# shellcheck disable=SC1091
source "$REPO/envs/local/rc365_env.sh"
cd "$REPO"
# libc++ for numba's llvmlite under mjpython (the window): the env's rpath does not reach the system one in /usr/lib
export DYLD_FALLBACK_LIBRARY_PATH="/usr/lib:${SIM_PYTHON%/bin/python}/lib${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
case "${1:-}" in demo) PY="$RC365_MJPYTHON";; *) PY="$RC365_PYTHON";; esac
# robosuite 1.5.2 + RoboCasa 1.0.1 only for this command, in front of the simulator env's packages (LIBERO's sim.sh is untouched)
export PYTHONPATH="$RC365_PYTHONPATH${PYTHONPATH:+:$PYTHONPATH}"
exec "$PY" "$REPO/scripts/local/rc365.py" "$@"
