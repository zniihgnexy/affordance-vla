"""Inputs of the affordance-map report (AFFO-79): a read-only copy of a few small files from the server's NAS, slimmed, into
`report/media/affordance_map_report/inputs/` (about 6 MB, tracked). The report's figures are drawn from these files only, on the Mac.

    python scripts/report/amap_pull.py            # needs `ssh estar`; reads the NAS, writes nothing there

Run once; the build script (`build_affordance_map_report.py`) does not need the server. `SOURCES` lists what is read.
"""

from __future__ import annotations

import io
import json
import subprocess
import tarfile
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "report/media/affordance_map_report/inputs"
NAS = "/mnt/nas/xinyizheng/affordance_vla/runs/rc365_category"
SERVER_PY = "/data/xinyizheng/envs/affordance-vla/bin/python"
S41, BENCH, REG = f"{NAS}/s4_1_v1", f"{NAS}/s5_bench_v1", f"{NAS}/s5_2_reg_v1"
CF = "counterfactual/samples"
CELLS = ("M_tall_thin", "M_seen")
TARGET_EPISODES = {"mug_4": 0, "mug_7": 2, "mug_9": 3, "mug_5": 5, "mug_8": 7}  # first target-split demonstration of each mug
CF_SAMPLES = {  # source demonstration 2 of the pretrain split and its counterfactuals (EXPERIMENTS.md section 26)
    "source": ("labels/CoffeeSetupMug/episode_000002/category_event.npz", None),
    "shift +1.5 cm": ("", f"{CF}/CoffeeSetupMug/cf_CoffeeSetupMug_0002_shift_m_+0.015"),
    "shift -1.5 cm": ("", f"{CF}/CoffeeSetupMug/cf_CoffeeSetupMug_0002_shift_m_-0.015"),
    "shift -3 cm": ("", f"{CF}/CoffeeSetupMug/cf_CoffeeSetupMug_0002_shift_m_-0.030"),
    "turn +30 deg": ("", f"{CF}/CoffeeSetupMug/cf_CoffeeSetupMug_0002_azimuth_deg_+30.000"),
    "other mug (as placed)": ("", f"{CF}/CoffeeSetupMug/cfa_CoffeeSetupMug_0002_mug_18_as_placed"),
    "other mug (handle aligned)": ("", f"{CF}/CoffeeSetupMug/cfa_CoffeeSetupMug_0002_mug_13_handle_aligned"),
    "drawer": ("labels/OpenDrawer/episode_000000/category_event.npz", None),
    "drawer slid +3 cm": ("", f"{CF}/OpenDrawer/cf_OpenDrawer_0000_slide_m_+0.030"),
    "drawer slid -3 cm": ("", f"{CF}/OpenDrawer/cf_OpenDrawer_0000_slide_m_-0.030"),
}
SOURCES = {
    "category template": f"{S41}/model/mug_handle.npz (+ build.json)",
    "carried labels, five target mugs": f"{S41}/labels_target/CoffeeSetupMug/episode_00000{{0,2,3,5,7}}/category_event.npz",
    "carried label, tall_thin mug": f"{S41}/s40_scenes/M_tall_thin/scene_0/category_event.npz",
    "counterfactuals of source demonstration 2 and drawer 0": f"{S41}/counterfactual/samples/*/{{sample.npz,record.json,labels_moved/category_event.npz}}",
    "transfer checks": f"{S41}/transfer/{{mug_handle_target_check,drawer_handle_target_check,s4_0_variants}}.json, {S41}/counterfactual/summary.json",
    "read-outs and truth, 2 cells x 60 frames": f"{REG}/preds/b_geo/*.json, {BENCH}/truth/*.json, frame fields of {BENCH}/frames/*.npz",
    "scores": f"{REG}/scores/scores.json, {NAS}/s5_3_point_v1/scores/scores.json",
}

_FRAME_FIELDS = """
import json, numpy as np
out = {}
for c in %r:
    for i in range(60):
        z = np.load("%s/frames/%%s_%%03d.npz" %% (c, i), allow_pickle=True)
        out["%%s_%%03d" %% (c, i)] = {k: np.asarray(z[k]).tolist() for k in
            ("gt_contact_base", "frame_origin_base", "frame_axes_base", "frame_scale")} | {"describe": str(z["describe"])}
print(json.dumps(out))
"""


def _ssh(cmd: str) -> bytes:
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=25", "estar", cmd], check=True, capture_output=True).stdout


def fetch(dest: Path) -> None:
    """Read the files of `SOURCES` into `dest` (one `tar` stream per folder, plus the frame fields as JSON)."""
    s41 = ["model/mug_handle.npz", "model/build.json", "counterfactual/summary.json", "labels_target/selection.json",
           "transfer/mug_handle_target_check.json", "transfer/drawer_handle_target_check.json", "transfer/s4_0_variants.json",
           "s40_scenes/M_tall_thin/scene_0/category_event.npz", "s40_scenes/M_tall_thin/scene_0/numbers.json"]  # fmt: skip
    s41 += [f"labels_target/CoffeeSetupMug/episode_{e:06d}/category_event.npz" for e in TARGET_EPISODES.values()]
    for src, sample in CF_SAMPLES.values():
        s41 += [src] if src else [f"{sample}/{f}" for f in ("sample.npz", "record.json", "labels_moved/category_event.npz")]
    reg = [f"preds/b_geo/{c}_{i:03d}.json" for c in CELLS for i in range(60)] + ["scores/scores.json"]
    bench = [f"truth/{c}_{i:03d}.json" for c in CELLS for i in range(60)]
    for root, files, sub in ((S41, s41, "s4_1_v1"), (REG, reg, "s5_2_reg_v1"), (BENCH, bench, "s5_bench_v1")):
        data = _ssh(f"cd {root} && tar cf - {' '.join(files)}")
        (dest / sub).mkdir(parents=True, exist_ok=True)
        tarfile.open(fileobj=io.BytesIO(data)).extractall(dest / sub, filter="data")
    (dest / "s5_3_scores.json").write_bytes(_ssh(f"cat {NAS}/s5_3_point_v1/scores/scores.json"))
    script = _FRAME_FIELDS % (CELLS, BENCH)
    (dest / "frame_fields.json").write_bytes(_ssh(f"{SERVER_PY} - <<'EOF'\n{script}\nEOF"))


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def slim_template(raw: Path, out: Path) -> None:
    z = np.load(raw / "s4_1_v1/model/mug_handle.npz", allow_pickle=True)
    w, v = np.linalg.eigh(z["tensor"])  # dominant closing line of the summed grasps at every template point
    total = z["total"]
    np.savez_compressed(
        out / "template_mug_handle.npz", points=z["points"].astype("f4"), score=(total / total.max()).astype("f4"),
        closing=v[:, :, -1].astype("f4"), agreement=(w[:, -1] / np.maximum(w.sum(1), 1e-12)).astype("f4"),
        approach=_unit(z["approach"]).astype("f4"), meta=str(z["meta"]),
    )  # fmt: skip


def _label(path: Path) -> dict:
    z = np.load(path, allow_pickle=True)
    keys = ("contact", "closing", "approach", "rel", "gripper", "event_step", "surface_base", "surface_score")
    out = {k: np.asarray(z[k]) for k in keys if k in z.files}
    out["shape"] = str(z["shape"]) if "shape" in z.files else "{}"
    return out


def slim_labels(raw: Path, out: Path) -> None:
    items = {name: raw / f"s4_1_v1/labels_target/CoffeeSetupMug/episode_{e:06d}/category_event.npz" for name, e in TARGET_EPISODES.items()}
    items["tall_thin"] = raw / "s4_1_v1/s40_scenes/M_tall_thin/scene_0/category_event.npz"
    carried = {}
    for name, path in items.items():
        z = np.load(path, allow_pickle=True)
        if name == "tall_thin":  # the scene file stores the label without the contact key names of the demonstrations
            carried[name] = {"contact": z["point_per_step"][0], "closing": z["closing"], "approach": z["approach"],
                             "surface_base": z["surface_base"], "surface_score": z["surface_score"], "shape": str(z["shape"])}  # fmt: skip
        else:
            carried[name] = _label(path)
    cf = {}
    for name, (src, sample) in CF_SAMPLES.items():
        base = raw / "s4_1_v1" / (src or f"{sample}/labels_moved/category_event.npz")
        cf[name] = _label(base)
        if sample:
            cf[name]["record"] = json.loads((raw / "s4_1_v1" / sample / "record.json").read_text())
    for tag, group in (("carried", carried), ("counterfactual", cf)):
        flat = {}
        for name, d in group.items():
            flat.update({f"{name}::{k}": v for k, v in d.items() if k != "record"})
        np.savez_compressed(out / f"{tag}_surfaces.npz", **flat)
    records = {n: {k: d["record"].get(k) for k in ("sample", "family", "value", "kept", "success", "success_step", "replay_success")}
               for n, d in cf.items() if "record" in d}  # fmt: skip
    (out / "counterfactual_records.json").write_text(json.dumps(records, indent=1))


def slim_readouts(raw: Path, out: Path) -> None:
    fields = json.loads((raw / "frame_fields.json").read_text())
    rows = []
    for key, f in fields.items():
        cell, idx = key.rsplit("_", 1)
        pred = json.loads((raw / f"s5_2_reg_v1/preds/b_geo/{key}.json").read_text())
        rec = pred["record"]
        grasp = rec["grasps"][0] if rec else None
        tg = json.loads((raw / f"s5_bench_v1/truth/{key}.json").read_text())["truth_record"]["grasps"][0]
        rows.append({"cell": cell, "index": int(idx), "status": pred["status"], "truth": f["gt_contact_base"],
                     "origin": f["frame_origin_base"], "axes": f["frame_axes_base"], "scale": f["frame_scale"],
                     "point": grasp["point"] if grasp else None, "approach": grasp["approach"] if grasp else None,
                     "closing": grasp["closing"] if grasp else None, "fit": pred["info"],
                     "truth_closing": tg["closing"], "truth_approach": tg["approach"]})  # fmt: skip
    (out / "readouts_b_geo.json").write_text(json.dumps(rows))


def slim_numbers(raw: Path, out: Path) -> None:
    keep = {}
    for name in ("mug_handle_target_check", "drawer_handle_target_check"):
        keep[name] = json.loads((raw / f"s4_1_v1/transfer/{name}.json").read_text())
    s40 = json.loads((raw / "s4_1_v1/transfer/s4_0_variants.json").read_text())
    keep["s4_0_variants"] = {c: {"pooled": v.get("pooled"), "line": v.get("line")} for c, v in s40["cells"].items() if c == "M_tall_thin"}
    keep["counterfactual_summary"] = json.loads((raw / "s4_1_v1/counterfactual/summary.json").read_text())
    keep["scores_s5_2"] = json.loads((raw / "s5_2_reg_v1/scores/scores.json").read_text())
    keep["scores_s5_3"] = json.loads((raw / "s5_3_scores.json").read_text())
    (out / "numbers_sources.json").write_text(json.dumps(keep))


def main() -> None:
    INPUTS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp)
        fetch(raw)
        for step in (slim_template, slim_labels, slim_readouts, slim_numbers):
            step(raw, INPUTS)
    total = sum(p.stat().st_size for p in INPUTS.iterdir())
    print(f"wrote {len(list(INPUTS.iterdir()))} files, {total / 1e6:.1f} MB, to {INPUTS}")


if __name__ == "__main__":
    main()
