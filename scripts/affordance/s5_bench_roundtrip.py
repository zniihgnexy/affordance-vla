"""S5 offline benchmark, reference (ii): the round-trip ceiling of the truth map (CPU, no simulator).

Paints the target's true category label as a map on the frame (pixel resolution, contact-depth and 3D layers, as the
S4-1 labels), puts it on the 14 x 14 grid of 16 px cells with the sub-cell offset (what a dense head outputs at 224
px), decodes it with the deployed decoder (`affordance/decode.py`, the 16 px + offset + 3D + contact-depth variant of
S1-1) and writes the top candidate as a prediction file. What this loses is the format, not any learning: it is the
best a head that learned the truth map perfectly could do on these frames.

  python scripts/affordance/s5_bench_roundtrip.py --root $W/runs/rc365_category/s5_bench_v1 \
      --out $W/runs/rc365_category/s5_2_reg_v1/preds/roundtrip
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from affordance_vla.affordance import s5_bench as bench
from affordance_vla.affordance.decode import DecodeConfig, decode_maps
from affordance_vla.affordance.labels import Target, paint_view, patchify
from affordance_vla.affordance.record import Grasp, Part, Record
from affordance_vla.affordance.schema import BACKGROUND, Camera

SIGMA_M = 0.02  # the S4-1 label width
PATCH = 16
SOURCE = "roundtrip:truth_map"


def paint_and_decode(frame: dict) -> dict:
    truth = Record.from_dict(json.loads(frame["truth_record"]))
    g = truth.grasp(truth.selected)
    target = Target(
        1, truth.part.role, np.asarray(g.point), np.asarray(g.closing), np.asarray(g.approach), SIGMA_M, SOURCE
    )
    views = []
    for v in range(len(frame["depth"])):
        depth = frame["depth"][v]
        cam = Camera(f"view{v}", frame["K"][v], frame["T"][v], depth.shape)
        inst = np.where(frame["target_mask"][v], 1, BACKGROUND).astype(np.int32)
        views.append(patchify(paint_view(cam, depth, inst, [target], True, "ray", True, True), PATCH, True))
    cands = decode_maps(views, DecodeConfig.for_patch(PATCH, use_3d_layers=True, use_contact_depth=True))
    if not cands:
        return {"record": None, "status": "no_record", "info": {"n_candidates": 0}}
    c = cands[0]
    approach = c.approach - (c.approach @ c.closing) * c.closing
    grasp = Grasp("g0", SOURCE, c.point.tolist(), approach.tolist(), c.closing.tolist(), 0.0, 0.0)
    part = Part("mug", truth.part.role, "base", "estimate", float(c.confidence), "")
    rec = Record(part, [grasp], None, selected="g0", frame="base", meta={"label_source": SOURCE})
    return {"record": rec.to_dict(), "status": "ok", "info": {"n_candidates": len(cands)}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", default="frames", help="frames, or frames_dev")
    ap.add_argument("--cells", nargs="*")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for path in (
        bench.frame_files(Path(args.root), args.cells)
        if args.frames == "frames"
        else sorted((Path(args.root) / args.frames).glob("*.npz"))
    ):
        (out / (path.stem + ".json")).write_text(json.dumps(paint_and_decode(bench.load_frame(path))))
        print(path.stem, flush=True)


if __name__ == "__main__":
    main()
