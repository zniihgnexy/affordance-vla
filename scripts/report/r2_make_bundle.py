"""R2 review pack, step 1 (server, CPU, seconds to minutes): the data bundle the notebook builder reads (AFFO-66).

Reads the evaluation folders `<eval>/<group>/` (episodes.jsonl, <cell>/<task>_<index>/{left,right}.mp4, track.npz, chunks.npz) and writes
`<out>/`:
  rows.json          one slim row per episode: group, cell, index, seed, success, steps, first event step, attribution class
                     (affordance_vla/analysis/s5_1_stats.classify), record / first-event distance to the true contact (cm), pick
                     class, frame match, the key steps (affordance_vla/analysis/s5_1_keyframes)
  selection.json     the review pack's episodes per cell (the rule of s5_1_stats.select_episodes, written before the results)
  thumbs/<group>/<cell>_<index>.jpg   five left-camera frames (start, approach, contact, 1 s after, end), 96 px each: the full
                     thumbnail page (every episode, not only the selected ones)
  episodes/<cell>_<index>/<group>/    for the selected episodes: track.npz, chunks.npz, episode.json, the plan queries (episode.json of
                     the replay), the recorded left / right frames a page draws (frames_<cam>.npz: JPEG bytes by recorded frame index),
                     and for K-Pred the frame / plan / dense-map files
Nothing in the evaluation folders is changed.
  python scripts/report/r2_make_bundle.py --eval $W/runs/rc365_category/s5_1_v1/eval --out $W/runs/rc365_category/s5_1_v1/r2_bundle
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np

from affordance_vla.analysis import s5_1_stats as st
from affordance_vla.analysis.s4_0_draw import frame_index as draw_frame_index
from affordance_vla.analysis.s5_1_keyframes import frame_index, key_steps

W = Path(os.environ.get("W", "/mnt/nas/xinyizheng/affordance_vla"))
TASK = {"M": "CoffeeSetupMug", "D": "OpenDrawer"}
THUMB_PX = 96
KEYS = ("start", "approach", "contact", "post", "end")


def read_frames(path: Path, wanted: set[int]) -> dict[int, np.ndarray]:
    import imageio.v2 as imageio

    out = {}
    reader = imageio.get_reader(str(path), format="FFMPEG")
    try:
        for k, frame in enumerate(reader):
            if k in wanted:
                out[k] = np.asarray(frame)[..., :3]
            if k >= max(wanted):
                break
    finally:
        reader.close()
    return out


def load_rows(eval_dir: Path) -> list[dict]:
    rows = []
    for group in st.GROUPS:
        path = eval_dir / group / "episodes.jsonl"
        if path.exists():
            rows += [{**json.loads(x), "group": group} for x in path.read_text().splitlines() if x.strip()]
    return rows


def folder(eval_dir: Path, row: dict) -> Path:
    return eval_dir / row["group"] / row["gallery"]


def steps_of(eval_dir: Path, row: dict) -> dict:
    plan = row.get("plan") or {}
    track = np.load(folder(eval_dir, row) / "track.npz")
    return key_steps(
        row["steps"], plan.get("first_event_step"), track["eef"], (plan.get("start") or {}).get("point_world")
    )


def slim(row: dict, steps: dict) -> dict:
    plan = row.get("plan") or {}
    cls, sub = st.classify(row)
    rec, fe = st.record_contact_m(row), st.first_event_m(row)
    return {
        "group": row["group"],
        "cell": row["condition"],
        "index": row["index"],
        "seed": row["seed"],
        "task": row["task"],
        "success": bool(row["success"]),
        "steps": row["steps"],
        "first_event_step": plan.get("first_event_step"),
        "class": cls,
        "sub": sub,
        "record_cm": None if rec is None else 100 * rec,
        "first_event_cm": None if fe is None else 100 * fe,
        "pick": st.pick_class(row),
        "frame_match": row_frame_ok(row),
        "built": row.get("built"),
        "layout_id": row.get("layout_id"),
        "style_id": row.get("style_id"),
        "key_steps": steps,
    }


def row_frame_ok(row: dict) -> bool | None:
    match = (row.get("plan") or {}).get("frame_match")
    return None if match is None else bool(match.get("base_body")) and bool(match.get("pixels"))


def thumb(eval_dir: Path, row: dict, steps: dict, out: Path) -> None:
    idx = {k: frame_index(steps["approach"] if k == "approach" else 0 if k == "start" else steps[k]) for k in KEYS}
    frames = read_frames(folder(eval_dir, row) / "left.mp4", set(idx.values()))
    last = max(frames) if frames else 0
    tiles = [
        cv2.resize(frames.get(idx[k], frames.get(last)), (THUMB_PX, THUMB_PX), interpolation=cv2.INTER_AREA)
        for k in KEYS
    ]
    target = out / "thumbs" / row["group"] / f"{row['condition']}_{row['index']:03d}.jpg"
    target.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(
        str(target), cv2.cvtColor(np.concatenate(tiles, axis=1), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 70]
    )


def needed_steps(track: dict, chunks: dict, steps: dict) -> list[int]:
    """Environment steps whose frames a page draws: start, the four key steps, the first three policy queries and the last
    query before the contact (panel F1)."""
    before = [int(s) for s in chunks["step"] if s <= steps["contact"]]
    queries = [int(s) for s in chunks["step"][:3]] + before[-1:]
    return sorted({0, steps["approach"], steps["contact"], steps["post"], steps["end"], *queries})


def episode_files(eval_dir: Path, row: dict, steps: dict, out: Path, kpred: Path) -> None:
    src, dst = folder(eval_dir, row), out / "episodes" / f"{row['condition']}_{row['index']:03d}" / row["group"]
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("track.npz", "chunks.npz"):
        shutil.copy(src / name, dst / name)
    shutil.copy(src / "episode.json", dst / "episode.json")
    shutil.copy(eval_dir / row["group"] / row["replay"] / "episode.json", dst / "plan_queries.json")
    track, chunks = dict(np.load(src / "track.npz")), dict(np.load(src / "chunks.npz"))
    wanted = {draw_frame_index(track["frame_step"], s) for s in needed_steps(track, chunks, steps)}
    for cam in ("left", "right"):
        frames = read_frames(src / f"{cam}.mp4", wanted)
        np.savez_compressed(dst / f"frames_{cam}.npz", **{f"f{k}": jpeg(v) for k, v in frames.items()})
    if row["group"] == "K-Pred":
        stem = f"{row['condition']}_{row['seed']}"
        (dst / "kpred").mkdir(exist_ok=True)
        for sub, ext, name in (
            ("frames", "npz", "frames.npz"),
            ("plans", "json", "plan.json"),
            ("maps", "npz", "maps.npz"),
        ):
            if (kpred / sub / f"{stem}.{ext}").exists():
                shutil.copy(kpred / sub / f"{stem}.{ext}", dst / "kpred" / name)


def jpeg(image: np.ndarray) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", type=Path, default=W / "runs/rc365_category/s5_1_v1/eval")
    ap.add_argument("--kpred", type=Path, default=W / "runs/rc365_category/s5_1_v1/kpred")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    rows = load_rows(args.eval)
    args.out.mkdir(parents=True, exist_ok=True)
    selection = {c: st.select_episodes(rows, c) for c in sorted({r["condition"] for r in rows})}
    (args.out / "selection.json").write_text(json.dumps(selection, indent=1))
    slim_rows = []
    for row in rows:
        steps = steps_of(args.eval, row)
        slim_rows.append(slim(row, steps))
        thumb(args.eval, row, steps, args.out)
        if row["index"] in selection[row["condition"]]["indices"]:
            episode_files(args.eval, row, steps, args.out, args.kpred)
    (args.out / "rows.json").write_text(json.dumps(slim_rows))
    print(len(slim_rows), "episodes;", {c: s["indices"] for c, s in selection.items()})


if __name__ == "__main__":
    main()
