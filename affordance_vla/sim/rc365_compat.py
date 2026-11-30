"""Import RoboCasa365 in the Mac's LIBERO simulator environment (`affordance-vla-sim`: Python 3.10, MuJoCo 3.2.3,
robosuite 1.4.0, numpy 1.24.4), where it is not installed.

`scripts/local/rc365.sh` puts the pinned checkouts of robosuite 1.5.2 and RoboCasa 1.0.1 (and a few pure-Python
packages) in front of that environment's packages with PYTHONPATH (`RC365_PYTHONPATH`); nothing is installed into the
environment and LIBERO's `sim.sh` is not affected. Two things in RoboCasa's own import refuse that environment and are
worked around here, for the length of the import only:

- `robocasa/__init__.py` asserts MuJoCo == 3.3.1 and numpy == 2.2.5; the version strings are set to those values while
  it is imported and restored afterwards (the code that follows does not use numpy 2 or MuJoCo 3.3 only features:
  the checks in `scripts/local/rc365.sh check-labels` / `check-render` say whether the results still match the server);
- `robocasa/utils/env_utils.py` imports h5py through a dataset-playback script; h5py 3.16 in that environment is built
  for numpy 2 and cannot load, so an empty `h5py` module stands in for it (no HDF5 file is read here: the
  demonstrations are LeRobot folders read by `robocasa365.py`).

On the server (the robocasa365 environment: MuJoCo 3.3.1, numpy 2.2.5) nothing is changed: versions match, h5py is real.
"""

from __future__ import annotations

import sys
import types

WANTED_MUJOCO, WANTED_NUMPY = "3.3.1", "2.2.5"


def import_robocasa():
    """`import robocasa` (registers the kitchen environments), with the workarounds above where they are needed."""
    if "robocasa" in sys.modules:
        return sys.modules["robocasa"]
    import mujoco
    import numpy

    try:
        import h5py  # noqa: F401
    except ImportError:
        sys.modules["h5py"] = types.ModuleType("h5py")
    real = mujoco.__version__, numpy.__version__
    import scipy.optimize  # noqa: F401  (scipy reads numpy's version when first imported)
    import scipy.spatial  # noqa: F401

    mujoco.__version__, numpy.__version__ = WANTED_MUJOCO, WANTED_NUMPY
    try:
        import robocasa
    finally:
        mujoco.__version__, numpy.__version__ = real
    return robocasa
