# Source this to run RoboCasa365 code on the Mac. There is ONE conda env per project on the Mac, `affordance-vla-sim`
# (Python 3.10, MuJoCo 3.2.3, numpy 1.24.4: the LIBERO simulator's); RoboCasa is NOT installed into it. Instead the pinned
# checkouts of robosuite 1.5.2 and RoboCasa 1.0.1 and a few pure-Python packages (set up by setup_rc365_assets.sh) are put
# in front of it with PYTHONPATH, by scripts/local/rc365.sh only. See affordance_vla/sim/rc365_compat.py.
# Sets: RC365_MAIN (main clone: where git-ignored runs/ and data/ live), RC365_HOME (code + assets + extra packages),
# RC365_DATA (dataset root), RC365_PYTHONPATH, and (through sim_env.sh) SIM_PYTHON / SIM_MJPYTHON.
_RC_REPO="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)"
_RC_MAIN="$(cd "$(git -C "$_RC_REPO" rev-parse --git-common-dir 2> /dev/null || echo "$_RC_REPO/.git")/.." 2> /dev/null && pwd || echo "$_RC_REPO")"
export RC365_MAIN="${RC365_MAIN:-$_RC_MAIN}"   # the main clone: where git-ignored runs/ and data/ live
export RC365_HOME="${RC365_HOME:-$RC365_MAIN/third_party/rc365}"
export RC365_DATA="${RC365_DATA:-$RC365_MAIN/data/robocasa365}"
export RC365_PYTHONPATH="$RC365_HOME/robosuite:$RC365_HOME/robocasa365:$RC365_HOME/pydeps"
# shellcheck disable=SC1091
source "$_RC_REPO/envs/local/sim_env.sh" || return 1 2> /dev/null || exit 1
export RC365_PYTHON="$SIM_PYTHON" RC365_MJPYTHON="$SIM_MJPYTHON"
unset _RC_REPO _RC_MAIN
