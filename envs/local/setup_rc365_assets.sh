#!/usr/bin/env bash
# Put RoboCasa365's code, assets and a few pure-Python packages on this Mac WITHOUT a new conda env: the project has one Mac
# env, `affordance-vla-sim` (envs/local/setup_sim_env.sh), and nothing is installed into it. Instead, under RC365_HOME
# (default <main clone>/third_party/rc365, git-ignored):
#   - robosuite 1.5.2 and RoboCasa 1.0.1 at the commits the server uses, unpacked from codeload.github.com;
#   - the kitchen assets (7 zips, ~11 GB from the official Box links, ~24 GB unpacked; each zip deleted after unpacking);
#   - `pydeps/`: pure-Python / binary-wheel packages RoboCasa imports and the sim env lacks (pip --target --no-deps);
#   - RoboCasa's dataset root set to RC365_DATA (default <main clone>/data/robocasa365).
# scripts/local/rc365.sh puts these in front of the sim env's packages with PYTHONPATH, for its own commands only
# (affordance_vla/sim/rc365_compat.py says what is worked around). Safe to re-run: finished steps are skipped and every
# download resumes (curl -C -). A sleeping Mac only pauses it.
#   bash envs/local/setup_rc365_assets.sh      # needs >= 35 GB free on the disk; stops otherwise
# Then: bash scripts/local/fetch_rc365_data.sh, and bash scripts/local/rc365.sh demo ...
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
# shellcheck disable=SC1091
source "$HERE/rc365_env.sh"   # RC365_HOME (default <main clone>/third_party/rc365) and RC365_DATA (<main clone>/data/robocasa365)
THIRD="$RC365_HOME"
DL="$THIRD/_downloads"
ROBOCASA_SHA="${ROBOCASA_SHA:-7bfc60c9d26c02506d4265cbe0e86b35e6e25d42}"   # as envs/server/setup_robocasa365_env.sh
ROBOSUITE_SHA="${ROBOSUITE_SHA:-5ce6643f3092639d08f7b0f90ed1c6a84f50552c}"
PIP_INDEX="${PIP_INDEX:-https://mirrors.aliyun.com/pypi/simple/}"          # pypi.org is slow from here (measured 0.5 vs 1.7 MB/s)
BOX="https://utexas.box.com/shared/static"
MIN_FREE_GB="${MIN_FREE_GB:-35}"
mkdir -p "$DL" "$RC365_DATA"
export TMPDIR="$THIRD/_tmp"; mkdir -p "$TMPDIR"   # a temp dir that lives as long as the run (a login shell's temp dir may be removed while pip works)

free_gb=$(df -g "$THIRD" | awk 'NR==2 {print $4}')
if [ ! -f "$THIRD/.assets_done" ] && [ "$free_gb" -lt "$MIN_FREE_GB" ]; then
  echo "only $free_gb GB free on the disk of $THIRD (< $MIN_FREE_GB GB); stopping" >&2; exit 1
fi

fetch_repo() {   # fetch_repo <owner/name> <sha> <destination>
  [ ! -d "$3" ] || return 0
  local zip="$DL/$(basename "$3")-$2.zip" tmp="$DL/unpack_$(basename "$3")"
  curl -fsSL --retry 8 --retry-delay 5 --connect-timeout 20 -C - -o "$zip" "https://codeload.github.com/$1/zip/$2"
  rm -rf "$tmp"; python3 -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$zip" "$tmp"
  mv "$tmp"/* "$3"; rmdir "$tmp"; rm -f "$zip"
}
# Asset zips: "<Box id> <name> <folder it creates, relative to robocasa/models/assets> <unpack dir>" (as the server script).
ASSET_LIST="4i85ileasdvstmlln5sbvzptz7keuoy1 textures textures .
ebaad09k82tmfmlq6ohdkmrh8izl9vn5 generative_textures generative_textures .
zt9vbo38yb9f1alw9iuahck55hoa65y6 fixtures fixtures/accessories/stools .
idbncsadpnaz1jfl4i6m8qejawk7p9pi fixtures_lightwheel fixtures/windows .
03eionyo8fk3a9dsksq9jb8du5lqfw8h objaverse objects/objaverse objects
nwi1vrn5pgbo95kushkasa3nx1i012ff aigen_objs objects/aigen_objs objects
vckqvvkh1z8t69k8qcpcmee6k66stii4 objects_lightwheel objects/lightwheel objects"
ASSETS="$THIRD/robocasa365/robocasa/models/assets"

# 1 code (small), and 2 the asset zips, all in parallel because one connection to these hosts is slow
if [ ! -f "$THIRD/.assets_done" ]; then
  mkdir -p "$DL/assets"
  echo "$ASSET_LIST" | while read -r id name folder dest; do
    [ -d "$ASSETS/$folder" ] || echo "$id $name"
  done | xargs -P 7 -L 1 bash -c 'curl -fsSL --retry 20 --retry-delay 10 --connect-timeout 20 -C - -o "'"$DL"'/assets/$1.zip" "'"$BOX"'/$0.zip"' &
  ASSET_PID=$!
fi
fetch_repo ARISE-Initiative/robosuite "$ROBOSUITE_SHA" "$THIRD/robosuite" &
RS_PID=$!
fetch_repo robocasa/robocasa "$ROBOCASA_SHA" "$THIRD/robocasa365"
wait "$RS_PID"

# 3 the few packages RoboCasa imports that the sim env lacks, next to (not in) it; --no-deps, so nothing of the env is replaced
PY="$SIM_PYTHON"
"$PY" -m pip install -q --no-deps --target "$THIRD/pydeps" -i "$PIP_INDEX" gymnasium==0.29.1 Farama-Notifications==0.0.4 lxml==6.1.3

# 4 assets: wait for the downloads, then unpack each zip and delete it
if [ -n "${ASSET_PID:-}" ]; then
  wait "$ASSET_PID"
  echo "$ASSET_LIST" | while read -r id name folder dest; do
    [ ! -d "$ASSETS/$folder" ] || continue
    "$PY" -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" "$DL/assets/$name.zip" "$ASSETS/$dest"
    [ -d "$ASSETS/$folder" ] || { echo "$name.zip did not create $folder" >&2; exit 1; }
    rm -f "$DL/assets/$name.zip"; echo "unpacked $name"
  done
  touch "$THIRD/.assets_done"
fi

# 5 private macros: dataset root inside the repo (git-ignored); robosuite warns until it has a private macro file
MACROS="$THIRD/robocasa365/robocasa/macros_private.py"
[ -f "$MACROS" ] || cp "$THIRD/robocasa365/robocasa/macros.py" "$MACROS"
sed -i '' "s|^DATASET_BASE_PATH = .*|DATASET_BASE_PATH = \"$RC365_DATA\"|" "$MACROS"
RS_MACROS="$THIRD/robosuite/robosuite/macros_private.py"
[ -f "$RS_MACROS" ] || cp "$THIRD/robosuite/robosuite/macros.py" "$RS_MACROS"

# 6 the sim env against the server's RoboCasa env (where the Mac differs), and what this occupies
"$PY" -m pip freeze --exclude-editable > "$THIRD/sim_env_freeze.txt"
"$PY" "$REPO/scripts/local/compare_freeze.py" "$REPO/envs/server/robocasa365_env_freeze.txt" "$THIRD/sim_env_freeze.txt" \
  | tee "$THIRD/freeze_vs_server.txt" | tail -n 25
du -sh "$THIRD/robocasa365" "$THIRD/robosuite" "$THIRD/pydeps" | sed 's/^/size: /'
echo "RC365-ASSETS-READY: $THIRD (python: $PY)"
