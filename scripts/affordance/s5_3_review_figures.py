"""S5-3 review pack (offline): thumbnails of every frame, the round pages the written rule picks, the summary page.

Reads the benchmark root (frames, truth, manifest), the prediction folders of the methods (`preds/<name>/`, the main
model's raw outputs in `outputs/<main>/`) and `scores.json` of `s5_bench_score.py`. Writes JPEGs, `selection.json` and
`numbers.json` into `--media`. CPU only.

  python scripts/affordance/s5_3_review_figures.py --run $W/runs/rc365_category/s5_3_point_v1 \
      --scores $W/runs/rc365_category/s5_3_point_v1/scores --main pointmap_main --reference s32 \
      --ref-preds $W/runs/rc365_category/s5_2_reg_v1/preds/s32 --media report/media/s5_3_point_head
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from affordance_vla.affordance import s5_bench as bench
from affordance_vla.config import load_config
from affordance_vla.viz import point_pages as pg
from affordance_vla.viz import point_panels as pp

REPO = Path(__file__).resolve().parents[2]
LABELS = {
    "pointmap_main": "main (all frames, VLM)",
    "pointmap_no_vlm": "ablation: no VLM",
    "pointmap_frames_654": "ablation: 654 frames",
    "s32": "S3-2 head",
    "roundtrip": "round-trip ceiling",
}


def head_commit() -> str:
    return subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--short=9", "HEAD"], capture_output=True, text=True
    ).stdout.strip()


def page_data(root: Path, run: Path, main: str, name: str, record: dict | None, ckpt: str) -> pp.PageData:
    frame = bench.load_frame(root / "frames" / f"{name}.npz")
    with np.load(run / "outputs" / main / f"{name}.npz") as z:
        out = {k: z[k] for k in z.files}
    desc = frame.get("describe", "{}")
    desc = json.loads(desc) if isinstance(desc, str) else desc
    header = {
        "task": frame["task"],
        "cell": frame["cell"],
        "instance": desc.get("instance") or desc.get("handle") or next(iter(desc.get("objects", {}).values()), "?"),
        "scale": desc.get("object_scale", "1 (not scaled)"),
        "seed": frame["seed"],
        "method": main,
        "checkpoint": ckpt,
        "commit": head_commit(),
        "frame_sha": frame["frame_sha"],
    }
    return pp.PageData(name, frame, out, record, header)


def thumb_items(root: Path, preds: Path, rows: list[dict]) -> list[dict]:
    items = []
    for r in rows:
        frame = bench.load_inputs(root / "frames" / f"{r['name']}.npz")
        truth = json.loads((root / "truth" / f"{r['name']}.json").read_text())["truth_record"]["grasps"][0]["point"]
        pred = json.loads((preds / f"{r['name']}.json").read_text())["record"]
        point = None
        if pred:
            g = next(g for g in pred["grasps"] if g["id"] == pred["selected"])
            point = np.asarray(g["point"])
        cam = pp.PageData(r["name"], {"rgb": frame["rgb"], "K": frame["K"], "T": frame["T"]}, {}, None).cams[0]
        items.append(
            {
                "rgb": frame["rgb"][0],
                "cam": cam,
                "truth": np.asarray(truth),
                "point": point,
                "name": r["name"],
                "cls": r["cls"],
                "error_cm": None if not np.isfinite(r["error_cm"]) else r["error_cm"],
            }
        )
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--bench", help="benchmark root (default: the run config's)")
    ap.add_argument("--scores", required=True, help="folder with scores.json")
    ap.add_argument("--main", default="pointmap_main")
    ap.add_argument("--reference", default="s32")
    ap.add_argument("--ref-preds", required=True)
    ap.add_argument("--media", required=True)
    ap.add_argument("--registered", default="configs/affordance/s5_score.yaml")
    args = ap.parse_args()
    run, media = Path(args.run), Path(args.media)
    reg = load_config(REPO / args.registered)
    scores = json.loads((Path(args.scores) / "scores.json").read_text())
    root = Path(args.bench or json.loads((run / "run_record.json").read_text())["bench_root"])
    manifest = json.loads((root / "manifest.json").read_text())
    cells = [*reg["cells"]["main"], *reg["cells"]["auxiliary"]]
    rows = {c: scores["cells"][c]["rows"][args.main] for c in cells}
    ref = {c: scores["cells"][c]["rows"][args.reference] for c in cells}
    picks = pg.select_rounds(rows, ref)
    (media / "pages").mkdir(parents=True, exist_ok=True)
    (media / "selection.json").write_text(json.dumps({"rule": pg.select_rounds.__doc__, "picks": picks}, indent=1))
    ckpt = str(run / "heads" / f"{args.main.removeprefix('pointmap_')}_s0.pt")
    for cell in cells:
        names = [f["name"] for f in manifest["frames"] if f["cell"] == cell]
        pg.thumbs_page(
            thumb_items(root, run / "preds" / args.main, rows[cell]),
            f"{cell}: all {len(names)} frames, {args.main}",
            media / f"thumbs_{cell}.jpg",
        )
    for p in picks:
        pred = json.loads((run / "preds" / args.main / f"{p['name']}.json").read_text())["record"]
        d = page_data(root, run, args.main, p["name"], pred, ckpt)
        pg.round_page(d, p["roles"], media / "pages" / f"round_{p['name']}.jpg")
    methods = {m: LABELS.get(m, m) for m in scores["cells"][cells[0]]["summary"]}
    pg.summary_page(scores, methods, cells, media / "summary.jpg", reg["pass_line"])
    size = sum(f.stat().st_size for f in media.rglob("*.jpg"))
    print(f"{len(picks)} round pages, {size / 1e6:.1f} MB of JPEG in {media}")


if __name__ == "__main__":
    main()
