"""Save and load a `ViewMap` (npz, float16 for the layers that are not geometry) and the sample files of S1-1."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from affordance_vla.affordance.schema import Camera, ViewMap

_OPT = ("dir3d", "appr3d", "offset")  # saved as float16
_OPT32 = ("cdepth",)  # metres: kept as float32


def save_view(vm: ViewMap, path: Path | str) -> None:
    arrays = {
        "score": vm.score.astype(np.float16),
        "dir2": vm.dir2.astype(np.float16),
        "depth": vm.depth.astype(np.float32),
        "inst": vm.inst.astype(np.int16),
        "conf": vm.conf.astype(np.float16),
    }
    arrays |= {k: getattr(vm, k).astype(np.float16) for k in _OPT if getattr(vm, k) is not None}
    arrays |= {k: getattr(vm, k).astype(np.float32) for k in _OPT32 if getattr(vm, k) is not None}
    meta = {"camera": vm.camera.to_dict(), "kinds": {str(k): v for k, v in vm.kinds.items()}, "patch": vm.patch}
    np.savez_compressed(path, meta=np.array(json.dumps(meta)), **arrays)


def load_view(path: Path | str) -> ViewMap:
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        opt = {k: z[k].astype(np.float32) for k in _OPT + _OPT32 if k in z.files}
        return ViewMap(
            Camera.from_dict(meta["camera"]),
            z["score"].astype(np.float32),
            z["dir2"].astype(np.float32),
            z["depth"].astype(np.float32),
            z["inst"].astype(np.int32),
            z["conf"].astype(np.float32),
            {int(k): v for k, v in meta["kinds"].items()},
            int(meta["patch"]),
            **opt,
        )
