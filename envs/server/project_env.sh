#!/usr/bin/env bash
# Activate the project's ONE conda env on the A6000 server (source this file; AFFO-33, decision 24B). CPU only: it sets
# variables and the search path, nothing is started. Built by setup_project_env.sh. The four old envs' scripts
# (starvla / robocasa365_env.sh / libero_env.sh / hot3d_env.sh) stay as they are until the project lead lets them go.
#
#   source envs/server/project_env.sh                 training, policy server, tests, HOT3D (no simulator needed)
#   source envs/server/project_env.sh libero          + LIBERO simulator (libero-pro: the LIBERO-PRO fork instead, as libero_pro_env.sh)
#   source envs/server/project_env.sh rc365           + RoboCasa365 simulator (robosuite 1.5.2 + RoboCasa in front of the env's
#                                                       robosuite 1.4.0, see setup_project_env.sh)
# `libero`, `libero-pro` and `rc365` change the module search path, so use one of them per shell (a command that needs both has no use today).
# Sets: PROJECT_PYTHON (also LIBERO_PYTHON, RC365_PYTHON: the same interpreter, so the commands of EXPERIMENTS.md work with
# either set of scripts), W, HOT3D_DIR, and for the simulators software rendering and the numba cache.
W="${W:-/mnt/nas/xinyizheng/affordance_vla}"
export W
PROJECT_ENV_PREFIX="${PROJECT_ENV_PREFIX:-/data/xinyizheng/envs/affordance-vla}"
# shellcheck disable=SC1090
source ~/anaconda3/etc/profile.d/conda.sh
conda activate "$PROJECT_ENV_PREFIX"
export PROJECT_PYTHON="$PROJECT_ENV_PREFIX/bin/python" LIBERO_PYTHON="$PROJECT_ENV_PREFIX/bin/python" RC365_PYTHON="$PROJECT_ENV_PREFIX/bin/python"
export HOT3D_DIR="${HOT3D_DIR:-$W/data/hot3d}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

for _flavour in "$@"; do
  case "$_flavour" in
    libero | libero-pro)   # the plain LIBERO checkout, or the LIBERO-PRO fork (perturbed suites; imported in its place)
      if [ "$_flavour" = libero-pro ]; then
        export LIBERO="${LIBERO_PRO:-$W/repos/LIBERO-PRO}" LIBERO_CONFIG_PATH="$W/cache/libero_pro_config"
      else
        export LIBERO="${LIBERO:-$W/repos/LIBERO}" LIBERO_CONFIG_PATH="$W/cache/libero_config"   # holds config.yaml; without it LIBERO prompts on import
      fi
      # LIBERO is imported from its checkout; numpy 1.24.4 (the old libero env's) goes in front of the env's 1.26.4, because the
      # simulator's states and renders differ in the last digits between the two (AFFO-33 check), and past results used 1.24.4
      export PYTHONPATH="$LIBERO:${LIBERO_DEPS:-$W/cache/libero_pydeps}${PYTHONPATH:+:$PYTHONPATH}"
      export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1                 # LIBERO's start states are pickles; torch >= 2.6 refuses them by default
      export NUMBA_CACHE_DIR="$W/cache/numba" ;;
    rc365)
      export ROBOCASA_DIR="$W/repos/robocasa365"
      export PYTHONPATH="$W/repos/robosuite:$ROBOCASA_DIR:${RC365_DEPS:-$W/cache/rc365_pydeps}${PYTHONPATH:+:$PYTHONPATH}"
      export NUMBA_CACHE_DIR="$W/cache/numba_rc365"
      # numba 0.61.2 / llvmlite 0.44 segfault in the LLVM optimiser while compiling the object-placement sampler
      # (robocasa/utils/placement_samplers.py) on this server (Xeon 8352V); without optimisation it compiles and caches.
      export NUMBA_OPT=0 ;;
    *) echo "project_env.sh: unknown flavour '$_flavour' (libero | libero-pro | rc365)" >&2; return 2 2> /dev/null || exit 2 ;;
  esac
  # Software rendering: the simulator must not open a context on a GPU (cards are shared and queued); libOSMesa lives in the env
  export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
  export LD_LIBRARY_PATH="$PROJECT_ENV_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
done
unset _flavour
