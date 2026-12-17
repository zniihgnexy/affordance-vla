"""Pages of the S5-2 review pack (AFFO-71): thumbnails, episode pages A-E, summary page.

Reads the benchmark frames, the prediction files of the tiers and `scores.json` on the NAS (no simulator, CPU); writes
into the media folder. Frames of the episode pages are chosen by `affordance/s5_review.py` (rule fixed before scoring).

  python scripts/affordance/s5_2_figures.py --run $W/runs/rc365_category/s5_2_reg_v1 \
      --bench $W/runs/rc365_category/s5_bench_v1 --media report/media/s5_2_category_reg
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

from affordance_vla.affordance import category as cat
from affordance_vla.affordance import s5_bench as bench
from affordance_vla.affordance import s5_review as review
from affordance_vla.config import git_commit, load_config
from affordance_vla.viz import s5_pages as pg
from affordance_vla.viz import s5_summary as sm
from affordance_vla.viz.s5_failure import failure_type

REPO = Path(__file__).resolve().parents[2]
MAIN_CELLS = ("M_seen", "M_tall_thin")
TIERS = ("b_geo", "b_oracle", "s32")
SUMMARY_TIERS = ["b_geo", "b_oracle", "s32", "roundtrip"]
REVIEW_PAIRS = {"b_geo": "s32", "b_oracle": "b_geo"}  # tier -> the reference of its "methods disagree" rule


def register_settings(cfg: dict):
    spec = importlib.util.spec_from_file_location("reg", REPO / "scripts/affordance/s5_2_register.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.settings(cfg)


def pred_of(run: Path, tier: str, name: str) -> dict:
    return json.loads((run / "preds" / tier / f"{name}.json").read_text())


def head_lines(name: str, ctx: pg.Context, why: dict, commit: str, bench_commit: str) -> list[str]:
    row = ctx.rows["b_geo"]
    err = "no answer" if not np.isfinite(row["error_cm"]) else f"{row['error_cm']:.1f} cm"
    tf = ctx.truth
    shape = json.loads(str(tf.get("describe", {}).get("shape", "{}"))) if isinstance(tf.get("describe"), dict) else {}
    why_txt = "; ".join(f"{t}: {w}" for t, w in why.items())
    return [
        f"{name}   B-geo: {row['cls']} ({err}, status {row['status']})",
        f"task {tf['task']} | cell {tf['cell']} | seed {tf['seed']} | instruction: {tf['lang']} | "
        f"commit {commit} | benchmark {bench_commit} | frame hash {tf['frame_sha'][:12]}",
        f"why this page: {why_txt}. Figure annotations in English; 3D in the robot base frame, cm and degrees. "
        "Green = truth, red = model (B-geo), grey = candidates, yellow = filled by the simulator / the category.",
    ] + ([f"shape: {shape}"] if shape else [])


def thumbs(
    media: Path, bench_root: Path, run: Path, rows: dict, cell: str, tier: str, names: list[str], head: list[str]
):
    items = []
    for n in names:
        f = bench.load_inputs(bench_root / "frames" / f"{n}.npz")
        truth = json.loads((bench_root / "truth" / f"{n}.json").read_text())
        g = pg.grasp_of(pred_of(run, tier, n))
        r = next(x for x in rows[tier] if x["name"] == n)
        tp = np.asarray(pg.truth_grasp(truth).point)
        v = sm.best_view(f, tp)
        items.append(
            {
                "name": n,
                "rgb": f["rgb"][v],
                "K": f["K"][v],
                "T": f["T"][v],
                "truth": tp,
                "pred": None if g is None else g.point,
                "cls": r["cls"],
                "error_cm": r["error_cm"],
            }
        )
    return sm.thumb_page(media / f"thumbs_{cell}_{tier}.jpg", cell, items, head)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--media", required=True)
    ap.add_argument("--scores", default="scores")
    ap.add_argument("--scores-d", default="scores_d_seen")
    ap.add_argument("--config", default="configs/affordance/s5_register.yaml")
    args = ap.parse_args()
    run, root, media = Path(args.run), Path(args.bench), Path(args.media)
    media.mkdir(parents=True, exist_ok=True)
    work = Path(str(root).split("/runs/")[0])
    cfg = load_config(REPO / args.config)
    settings = register_settings(cfg)
    bcfg = load_config(REPO / "configs/affordance/s5_bench.yaml")
    model = cat.load_model(work / bcfg["models"]["mug_handle"])
    scores = json.loads((run / args.scores / "scores.json").read_text())
    scores["pass_cell"] = "M_tall_thin"
    commit, bench_commit = git_commit(REPO), scores["benchmark_commit"]
    numbers: dict = {
        "commit": commit,
        "benchmark_commit": bench_commit,
        "selection": {},
        "failures": {},
        "frame_types": {},
    }
    failures: dict = {}
    selected: dict[str, dict] = {}
    for cell in MAIN_CELLS:
        rows = scores["cells"][cell]["rows"]
        names = [r["name"] for r in rows["b_geo"]]
        cls = {t: {r["name"]: r["cls"] for r in rows[t]} for t in rows}
        for tier, ref in REVIEW_PAIRS.items():
            for item in review.select(names, cls[tier], cls[ref]):
                selected.setdefault(item["name"], {})[tier] = item["why"]
        failures[cell] = {}
        frame_types = {}
        for r in rows["b_geo"]:
            n = r["name"]
            truth = json.loads((root / "truth" / f"{n}.json").read_text())
            z = np.load(root / "frames" / f"{n}.npz", allow_pickle=False)
            info = pred_of(run, "b_geo", n)["info"]
            ty = failure_type(
                r["status"],
                r["cls"],
                z["frame_origin_base"],
                z["frame_axes_base"][0],
                info.get("centre_xy"),
                info.get("azimuth_rad"),
            )
            frame_types[n] = ty
            failures[cell][ty] = failures[cell].get(ty, 0) + 1
        numbers["frame_types"].update(frame_types)
        thumbs(
            media,
            root,
            run,
            rows,
            cell,
            "b_geo",
            names,
            [
                f"{cell}: all {len(names)} frames, B-geo (main tier). Green dot = truth, red dot = B-geo",
                "crops of the view that sees the mug nearer its centre; border green hit <= 3 cm, amber 3-10 cm, "
                "red wrong > 10 cm or no answer; the number under the index is the contact error",
            ],
        )
    numbers["failures"] = failures
    d_scores = json.loads((run / args.scores_d / "scores.json").read_text())
    drows = d_scores["cells"]["D_seen"]["rows"]
    thumbs(
        media,
        root,
        run,
        drows,
        "D_seen",
        "s32",
        [r["name"] for r in drows["s32"]],
        [
            "D_seen (auxiliary, drawer handles): all 60 frames, S3-2 head. Route B does not apply to drawers",
            "crops of the view that sees the mug nearer its centre; green dot = true contact, "
            "red dot = the head's contact; border = class",
        ],
    )
    pages = []
    for name, why in selected.items():
        cell = name.rsplit("_", 1)[0]
        frame = bench.load_frame(root / "frames" / f"{name}.npz")
        truth = json.loads((root / "truth" / f"{name}.json").read_text())
        preds = {t: pred_of(run, t, name) for t in TIERS}
        rows = {t: next(x for x in scores["cells"][cell]["rows"][t] if x["name"] == name) for t in TIERS}
        ctx = pg.episode_context(name, frame, truth, preds, rows, model, settings)
        head = head_lines(name, ctx, why, commit, bench_commit)
        pages.append(pg.episode_page(media / f"episode_{name}.jpg", ctx, head).name)
        numbers["selection"][name] = {"why": why, "page": pages[-1], "type": numbers["frame_types"][name]}
    sm.summary_page(
        media / "summary.jpg",
        scores,
        failures,
        SUMMARY_TIERS,
        "s32",
        [
            "S5-2 summary: route B (category-map registration from depth), the S3-2 head, the truth-map round trip",
            f"benchmark: 60 frames per cell, first frame after an S4-0 seed reset; B-geo reads two depth maps only; "
            f"commit {commit}; benchmark {bench_commit}",
        ],
    )
    numbers["scores"] = {"M": scores, "D_seen": d_scores}
    (media / "numbers.json").write_text(json.dumps(numbers, indent=1))
    print("pages", len(pages), "failures", failures)


if __name__ == "__main__":
    main()
