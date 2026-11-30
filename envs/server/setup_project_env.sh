#!/usr/bin/env bash
# Create the project's ONE conda env on the A6000 server (estar): /data/xinyizheng/envs/affordance-vla (AFFO-33, decision 24B).
# It replaces the four envs starvla / robocasa365 / libero / hot3d (kept untouched until the project lead says otherwise):
#   - base = the starvla env, pin for pin (requirements_project_base.txt, a pip freeze of starvla on 2026-11-30);
#   - extra = what the LIBERO, HOT3D and RoboCasa365 code needs on top (requirements_project_extra.txt);
#   - RoboCasa365's own pins (numpy 2.2.5, mujoco 3.3.1, robosuite 1.5.2, lerobot) conflict with the base; they are NOT
#     installed into the env: robosuite 1.5.2 + RoboCasa live in the NAS checkouts, the rest in a --target directory,
#     and `source envs/server/project_env.sh rc365` puts them in front of the env with PYTHONPATH. The LIBERO simulator gets
#     numpy 1.24.4 the same way (its results differ in the last digits under the base's 1.26.4).
# CPU and network only (no GPU, no queue). Safe to run again: finished steps are skipped.
# Usage on the server:  bash envs/server/setup_project_env.sh        To use the env:  source envs/server/project_env.sh [rc365|libero|hot3d]
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
W="${W:-/mnt/nas/xinyizheng/affordance_vla}"
ENV_PREFIX="${ENV_PREFIX:-/data/xinyizheng/envs/affordance-vla}"
STARVLA="${STARVLA:-$W/repos/starVLA}"
PIP_INDEX="${PIP_INDEX:-https://mirrors.aliyun.com/pypi/simple/}"   # pypi.org is slow from this server
WHEELHOUSE="$W/cache/wheelhouse"
FLASH_ATTN_WHEEL="$WHEELHOUSE/flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
HTK_COMMIT="${HTK_COMMIT:-1aed9608616f62b6468c9c1a1042d60e9c210c70}"   # facebookresearch/hand_tracking_toolkit, as setup_hot3d_env.sh
RC365_DEPS="${RC365_DEPS:-$W/cache/rc365_pydeps}"                      # RoboCasa365's own pins, only on PYTHONPATH of `project_env.sh rc365`
LIBERO_DEPS="${LIBERO_DEPS:-$W/cache/libero_pydeps}"                   # numpy 1.24.4 for the LIBERO simulator, `project_env.sh libero`

export CONDA_PKGS_DIRS="$W/cache/conda_pkgs" PIP_CACHE_DIR="$W/cache/pip"
mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$WHEELHOUSE" "$W/logs"

# shellcheck disable=SC1090
source ~/anaconda3/etc/profile.d/conda.sh
# mesalib < 25 still ships libOSMesa (software rendering for the simulators; removed from Mesa 25.1)
[ -x "$ENV_PREFIX/bin/python" ] || conda create -y -p "$ENV_PREFIX" --solver libmamba -c conda-forge \
  --override-channels python=3.10 "mesalib<25"
conda activate "$ENV_PREFIX"
ls "$ENV_PREFIX"/lib/libOSMesa.so* > /dev/null || { echo "libOSMesa is missing from $ENV_PREFIX/lib" >&2; exit 1; }

# the wheelhouse holds the large wheels (torch, CUDA libraries, flash-attn): pip alone downloads at ~0.8 MB/s here
pip_install() { python -m pip install --index-url "$PIP_INDEX" --find-links "$WHEELHOUSE" "$@"; }
pip_install --upgrade pip
python -c "import torch" 2> /dev/null || pip_install -r "$HERE/requirements_project_base.txt"
python -c "import starVLA" 2> /dev/null || pip_install -e "$STARVLA" --no-deps
python -c "import flash_attn" 2> /dev/null || python -m pip install --no-deps "$FLASH_ATTN_WHEEL"
pip_install -c "$HERE/requirements_project_base.txt" -r "$HERE/requirements_project_extra.txt"
python -c "import robosuite" 2> /dev/null || pip_install --no-deps robosuite==1.4.0
python -m pip install --no-deps "https://github.com/facebookresearch/hand_tracking_toolkit/archive/${HTK_COMMIT}.zip"

# RoboCasa365's pins, next to the env (not in it); --no-deps, the list names every package
[ -d "$RC365_DEPS/mujoco" ] || python -m pip install --no-deps --index-url "$PIP_INDEX" --target "$RC365_DEPS" \
  -r "$HERE/requirements_project_rc365.txt"

# the LIBERO simulator ran on numpy 1.24.4; the starvla pin is 1.26.4, and the two give states that differ in the last digits
[ -d "$LIBERO_DEPS/numpy" ] || python -m pip install --no-deps --index-url "$PIP_INDEX" --target "$LIBERO_DEPS" numpy==1.24.4

python -m pip freeze > "$W/logs/affordance_vla_env_freeze.txt"
echo "PROJECT-ENV-READY: $ENV_PREFIX (freeze: $W/logs/affordance_vla_env_freeze.txt)"
