"""R2 review pack: the data bundle the notebook builder reads (AFFO-66; Mac, numpy / matplotlib / cv2 only).

`scripts/report/r2_make_bundle.py` (server) writes `<bundle>/{rows.json, selection.json, thumbs/, episodes/<cell>_<index>/<group>/}`. `Bundle`
reads it; `BundleEpisode` is the S4-0 gallery's `Episode` (affordance_vla.analysis.s4_0_draw) over a bundle folder: the recorded frames
are the sparse set the bundle kept (JPEG bytes by recorded-frame index), everything else (track, chunks, overlays) is the same code.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from affordance_vla.analysis.s4_0_draw import Episode, frame_index

GROUPS = ("C0", "I-GT", "K-GT", "K-Pred")
TASK = {"M": "CoffeeSetupMug", "D": "OpenDrawer"}


class SparseFrames:
    """`frames[k]` for the recorded frame indices the bundle kept (decoded on use)."""

    def __init__(self, path: Path):
        self._z = np.load(path)

    def __getitem__(self, k: int) -> np.ndarray:
        key = f"f{int(k)}"
        if key not in self._z.files:
            raise KeyError(
                f"frame {k} was not kept in the bundle ({path_name(self._z)}); the bundle keeps the frames a page draws"
            )
        return cv2.cvtColor(cv2.imdecode(self._z[key], cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def path_name(z) -> str:
    return getattr(z, "fid", None) and getattr(z.fid, "name", "") or "npz"


class BundleEpisode(Episode):
    """One group's episode of a cell, from the bundle."""

    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.info = json.loads((self.folder / "episode.json").read_text())
        self.track = dict(np.load(self.folder / "track.npz"))
        self.chunks = dict(np.load(self.folder / "chunks.npz"))
        replay = json.loads((self.folder / "plan_queries.json").read_text())
        self.queries, self.plan = replay["plan_queries"], replay.get("plan") or {}
        self._frames = {c: SparseFrames(self.folder / f"frames_{c}.npz") for c in ("left", "right")}

    def kpred_episode(self):
        """K-Pred's episode as R0's `Episode` (frames.npz, plan.json, maps.npz under `kpred/`), or None if a file is missing."""
        from affordance_vla.viz.r0_data import Episode

        root = self.folder / "kpred"
        if not all((root / name).exists() for name in ("frames.npz", "plan.json", "maps.npz")):
            return None
        return Episode(root=root, row={"id": self.folder.parent.name, "map_check": None})


class Bundle:
    def __init__(self, root: Path, groups: tuple[str, ...] = GROUPS):
        self.root, self.groups = Path(root), groups
        self.rows = json.loads((self.root / "rows.json").read_text())
        self.selection = json.loads((self.root / "selection.json").read_text())
        self._index = {(r["group"], r["cell"], r["index"]): r for r in self.rows}

    def row(self, group: str, cell: str, index: int) -> dict | None:
        return self._index.get((group, cell, index))

    def groups_of(self, cell: str) -> list[str]:
        return [g for g in self.groups if any(r["group"] == g and r["cell"] == cell for r in self.rows)]

    def episode(self, group: str, cell: str, index: int) -> BundleEpisode | None:
        folder = self.root / "episodes" / f"{cell}_{index:03d}" / group
        return BundleEpisode(folder) if folder.exists() else None

    def thumb(self, group: str, cell: str, index: int) -> Path:
        return self.root / "thumbs" / group / f"{cell}_{index:03d}.jpg"


__all__ = ["Bundle", "BundleEpisode", "GROUPS", "TASK", "frame_index"]
