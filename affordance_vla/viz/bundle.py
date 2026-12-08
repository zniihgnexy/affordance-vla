"""Read the stage-2 data bundle (`scripts/affordance/s2_viz_export_bundle.py`); rebuild what the figures draw from it:
the maps of every head as the module's `ViewMap`s, the decoded candidates (by the module's own decoder), the truth.

Nothing here needs the NAS, the simulator or a GPU.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from affordance_vla.affordance import record as rec
from affordance_vla.affordance.decode import Candidate
from affordance_vla.affordance.heads.predict import decode_head_frame, regression_view_maps
from affordance_vla.affordance.schema import Camera, ViewMap
from affordance_vla.viz.framed import S2_1_FRAME, FramedCameras

HEADS = ("regression", "grid", "dense")
PATCH = {"dense": 14, "grid": 28, "regression": 28}  # pixels of the 224 px image per cell of the head's grid
SIZE = 224


@dataclass
class Frame:
    """One exported sample: images, cameras, depth, labels on both cell grids, raw outputs of the heads."""

    id: str
    root: Path
    meta: dict
    role: dict = field(default_factory=dict)

    @cached_property
    def arrays(self) -> dict[str, np.ndarray]:
        return {
            k: v.astype(np.float32) if v.dtype == np.float16 else v for k, v in np.load(self.root / "frame.npz").items()
        }

    @cached_property
    def rgb(self) -> np.ndarray:
        return np.stack(
            [cv2.cvtColor(cv2.imread(str(self.root / f"rgb_{v}.jpg")), cv2.COLOR_BGR2RGB) for v in range(2)]
        )

    @cached_property
    def cameras(self) -> list[Camera]:
        K, T = self.arrays["K"], self.arrays["T"]
        return [Camera(f"view{v}", K[v].astype(float), T[v].astype(float), (SIZE, SIZE)) for v in range(2)]

    @cached_property
    def framed_cameras(self) -> FramedCameras:
        return FramedCameras(S2_1_FRAME, tuple(self.cameras))

    @cached_property
    def targets(self) -> list[dict]:
        raw = json.loads((self.root / "targets.json").read_text())["targets"]
        return [
            {
                "record": rec.Record.from_dict(t["record"]),
                "kind": t["kind"],
                "source": t["source"],
                "named": t["named"],
                "inst": t["inst"],
            }
            for t in raw
        ]

    @property
    def demo(self) -> dict:
        return next(t for t in self.targets if t["source"] == "demo")

    @property
    def demo_grasp(self):
        return self.demo["record"].grasps[0]

    @property
    def lang(self) -> str:
        return self.meta.get("lang") or ""

    def pred(self, head: str, seed: int = 0) -> dict[str, np.ndarray]:
        return {k: v.astype(np.float32) for k, v in np.load(self.root / f"preds_{head}_s{seed}.npz").items()}

    def labels(self, grid: str) -> dict[str, np.ndarray]:
        return {k.split("_", 1)[1]: v for k, v in self.arrays.items() if k.startswith(grid + "_")}

    def truth_maps(self, grid: str = "dense") -> list[ViewMap]:
        """The label maps the heads are trained on, on the cells of `grid`, as ViewMaps (offset in pixels)."""
        lab, patch = self.labels(grid), PATCH[grid]
        out = []
        for v, cam in enumerate(self.cameras):
            valid = lab["valid"][v]
            out.append(
                ViewMap(
                    cam,
                    lab["score"][v],
                    np.zeros((2,) + lab["score"][v].shape, np.float32),
                    lab["depth"][v],
                    np.where(valid, np.maximum(lab["inst"][v], 0), -1).astype(np.int32),
                    valid.astype(np.float32),
                    {},
                    patch,
                    lab["dir3d"][v],
                    lab["appr3d"][v],
                    lab["offset"][v],
                    lab["cdepth"][v],
                )
            )
        return out

    def decode(self, head: str, seed: int = 0) -> tuple[list[Candidate], np.ndarray, list[ViewMap]]:
        """(candidates, the instruction's score of each, the decoded maps) of a head, by the module's decoder."""
        grid = "dense" if head == "dense" else "grid"
        depth_px = [d.astype(np.float32) for d in self.arrays["depth_px"]] if head == "regression" else None
        return decode_head_frame(
            head, self.pred(head, seed), self.cameras, PATCH[head], self.arrays[f"{grid}_depth"], depth_px
        )

    def regression_maps(self, seed: int = 0) -> list[ViewMap]:
        return regression_view_maps(
            self.pred("regression", seed), self.cameras, [d.astype(np.float32) for d in self.arrays["depth_px"]]
        )


class Bundle:
    def __init__(self, root: Path | str):
        self.root = Path(root)
        self.index = json.loads((self.root / "index.json").read_text())
        self.frames = {
            s["id"]: Frame(
                s["id"],
                self.root / "samples" / s["id"],
                json.loads((self.root / "samples" / s["id"] / "meta.json").read_text()),
                s,
            )
            for s in self.index["samples"]
        }

    @property
    def seeds(self) -> list[int]:
        return self.index["source"]["seeds"]

    @property
    def params(self) -> dict[str, int]:
        return self.index["head_params"]

    def by_role(self, role: str) -> list[Frame]:
        return [f for f in self.frames.values() if role in f.role["roles"]]

    def main_frames(self) -> list[Frame]:
        """The four type samples (drawer, door, knob, object), in the order of the config."""
        return [f for t in self.index["config"]["types"] for f in self.by_role(f"type:{t}")]

    @cached_property
    def rows(self) -> pd.DataFrame:
        return pd.read_csv(self.root / "tables" / "target_rows.csv.gz")

    def history(self, head: str, seed: int) -> list[dict]:
        return json.loads((self.root / "curves" / f"{head}_s{seed}_history.json").read_text())

    @cached_property
    def train_record(self) -> dict:
        return json.loads((self.root / "curves" / "train_record.json").read_text())

    def q7(self) -> dict:
        z = np.load(self.root / "q7" / "snapshots.npz", allow_pickle=True)
        meta = json.loads((self.root / "q7" / "meta.json").read_text())
        return {
            "arrays": {k: z[k] for k in z.files},
            "meta": meta,
            "summary": json.loads((self.root / "q7" / "q7_summary.json").read_text()),
        }

    def q7_cameras(self) -> FramedCameras:
        """The cameras of the Q7 images, posed in the frame of the Q7 points (`meta["frame"]`); 224 px."""
        spec = json.loads((self.root / "q7" / "cameras_base.json").read_text())
        return FramedCameras.from_mujoco(spec["frame"], spec["cameras"], SIZE)
