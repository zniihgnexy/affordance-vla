"""R2 review pack for S5-4, step 1 (server, CPU, minutes): the data bundle `build_s5_4_review.py` reads (AFFO-73).

As `r2_make_bundle.py` (AFFO-66), for the groups C0, K-GT, K-Pred (the 2D head) from AFFO-66's evaluation and K-Pred-Reg from this issue's:
`<view>` is a folder of links `C0, K-GT, K-Pred -> s5_1_v1/eval/<group>` and `K-Pred-Reg -> s5_4_v1/eval/K-Pred-Reg` (made here), so that the
AFFO-66 helpers read every group the same way. Writes `<out>/{rows.json, selection.json, thumbs/<group>/, episodes/<cell>_<index>/<group>/}`;
the selected episodes' folders also hold, for K-Pred, the head's frame / plan / dense-map files (as in AFFO-66) and, for K-Pred-Reg,
`reg/{frames.npz, plan.json, reg_map.npz}` (the frame, the plan file the loop read, route B's carried map). The rows carry the classes of
`s5_1_stats` computed with K-Pred-Reg read as K-Pred (`s5_4_stats.view`). Nothing in the evaluation folders is changed.

  python scripts/report/s5_4_make_bundle.py --out $W/runs/rc365_category/s5_4_v1/r2_bundle
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r2_make_bundle as base  # noqa: E402

from affordance_vla.affordance import category as cat  # noqa: E402
from affordance_vla.affordance import s5_4_plans as plans  # noqa: E402
from affordance_vla.analysis import s5_1_stats as st  # noqa: E402
from affordance_vla.analysis import s5_4_stats as st4  # noqa: E402
from affordance_vla.analysis.s4_0_draw import frame_index as draw_frame_index  # noqa: E402
from affordance_vla.analysis.s5_1_keyframes import key_steps  # noqa: E402
from affordance_vla.config import load_config  # noqa: E402

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
REPO = Path(__file__).resolve().parents[2]
BUNDLE_GROUPS = ("C0", "K-GT", "K-Pred", "K-Pred-Reg")
PAGE_GROUPS = ("K-GT", "K-Pred", "K-Pred-Reg")


def make_view(view: Path, eval_s5_1: Path, eval_s5_4: Path) -> None:
    view.mkdir(parents=True, exist_ok=True)
    for group, root in (("C0", eval_s5_1), ("K-GT", eval_s5_1), ("K-Pred", eval_s5_1), ("K-Pred-Reg", eval_s5_4)):
        link = view / group
        if not link.exists():
            link.symlink_to(root / group)


def load_rows(view: Path) -> list[dict]:
    rows = []
    for group in BUNDLE_GROUPS:
        path = view / group / "episodes.jsonl"
        if path.exists():
            rows += [{**json.loads(x), "group": group} for x in path.read_text().splitlines() if x.strip()]
    return rows


def slim(row: dict, steps: dict) -> dict:
    """The AFFO-66 row, with the classes computed as if the group were K-Pred (the group name is kept)."""
    as_pred = {**row, "group": st4.OLD} if row["group"] == st4.NEW else row
    out = base.slim(as_pred, steps)
    out["group"] = row["group"]
    return out


def reg_files(row: dict, dst: Path, kpred_reg: Path, frames_run: Path, model, cfg: dict) -> None:
    """`reg/` of a K-Pred-Reg episode: the frame the plan was read from, the plan file, route B's carried map."""
    stem = f"{row['condition']}_{row['seed']}"
    out = dst / "reg"
    out.mkdir(exist_ok=True)
    frame = frames_run / "frames" / f"{stem}.npz"
    shutil.copy(frame, out / "frames.npz")
    shutil.copy(kpred_reg / "plans" / f"{stem}.json", out / "plan.json")
    m = plans.register_map(model, plans.load_inputs(frame), cfg)
    if m is not None:
        np.savez_compressed(out / "reg_map.npz", **m)


def episode_files(view: Path, row: dict, steps: dict, out: Path, kpred: Path, extra: dict) -> None:
    src, dst = base.folder(view, row), out / "episodes" / f"{row['condition']}_{row['index']:03d}" / row["group"]
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("track.npz", "chunks.npz", "episode.json"):
        shutil.copy(src / name, dst / name)
    shutil.copy(view / row["group"] / row["replay"] / "episode.json", dst / "plan_queries.json")
    track, chunks = dict(np.load(src / "track.npz")), dict(np.load(src / "chunks.npz"))
    wanted = {draw_frame_index(track["frame_step"], s) for s in base.needed_steps(track, chunks, steps)}
    for cam in ("left", "right"):
        frames = base.read_frames(src / f"{cam}.mp4", wanted)
        np.savez_compressed(dst / f"frames_{cam}.npz", **{f"f{k}": base.jpeg(v) for k, v in frames.items()})
    stem = f"{row['condition']}_{row['seed']}"
    if row["group"] == "K-Pred":
        (dst / "kpred").mkdir(exist_ok=True)
        for sub, ext, name in (
            ("frames", "npz", "frames.npz"),
            ("plans", "json", "plan.json"),
            ("maps", "npz", "maps.npz"),
        ):
            if (kpred / sub / f"{stem}.{ext}").exists():
                shutil.copy(kpred / sub / f"{stem}.{ext}", dst / "kpred" / name)
    if row["group"] == "K-Pred-Reg":
        reg_files(row, dst, extra["kpred_reg"], kpred, extra["model"], extra["cfg"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-s5-1", type=Path, default=W / "runs/rc365_category/s5_1_v1/eval")
    ap.add_argument("--eval-s5-4", type=Path, default=W / "runs/rc365_category/s5_4_v1/eval")
    ap.add_argument("--kpred", type=Path, default=W / "runs/rc365_category/s5_1_v1/kpred")
    ap.add_argument("--kpred-reg", type=Path, default=W / "runs/rc365_category/s5_4_v1/kpred_reg")
    ap.add_argument("--view", type=Path, default=W / "runs/rc365_category/s5_4_v1/eval_view")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    make_view(args.view, args.eval_s5_1, args.eval_s5_4)
    rows = [r for r in load_rows(args.view) if r["condition"] in st4.CELLS]
    args.out.mkdir(parents=True, exist_ok=True)
    selection = {c: st.select_episodes(rows, c, st4.SELECT_GROUPS) for c in st4.CELLS}
    (args.out / "selection.json").write_text(json.dumps(selection, indent=1))
    bench = load_config(REPO / "configs/affordance/s5_bench.yaml")
    extra = {
        "kpred_reg": args.kpred_reg,
        "cfg": load_config(REPO / "configs/affordance/s5_register.yaml"),
        "model": cat.load_model(W / bench["models"]["mug_handle"]),
    }
    slim_rows = []
    for row in rows:
        track = np.load(base.folder(args.view, row) / "track.npz")
        plan = row.get("plan") or {}
        steps = key_steps(
            row["steps"], plan.get("first_event_step"), track["eef"], (plan.get("start") or {}).get("point_world")
        )
        slim_rows.append(slim(row, steps))
        base.thumb(args.view, row, steps, args.out)
        if row["index"] in selection[row["condition"]]["indices"]:
            episode_files(args.view, row, steps, args.out, args.kpred, extra)
    (args.out / "rows.json").write_text(json.dumps(slim_rows))
    print(len(slim_rows), "episodes;", {c: s["indices"] for c, s in selection.items()})


if __name__ == "__main__":
    main()
