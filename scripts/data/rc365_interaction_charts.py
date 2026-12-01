"""Charts of the results of checks 1-3 (AFFO-32): reads results.json of scripts/data/rc365_interaction_check.py and,
if present, of scripts/data/rc365_interaction_encoder.py; writes three PNGs. Needs matplotlib (the starvla env or the
Mac env). CPU only.

  /data/xinyizheng/envs/starvla/bin/python scripts/data/rc365_interaction_charts.py \\
      --config configs/rc365_interaction/charts.yaml
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from affordance_vla.config import load_config  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORK_DIR = "/mnt/nas/xinyizheng/affordance_vla"
CONTROL, DESCRIPTOR, ENCODER = "#8c8c8c", "#2a6fbb", "#d9822b"
FAMILY_NAMES = {"objects": "object grasps (mug / cup / bowl)", "parts": "parts (drawer / door / knob / faucet)"}


def load(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def retrieval_rows(check: dict, enc: dict | None, fam: str, which: str, tag: str, sets: dict) -> list:
    """(label, colour, value, ci) for the chosen sets of check 1 or 2 plus the encoder variants."""
    rows = []
    block = check["families"][fam][which][tag]
    for label, (name, colour) in sets.items():
        r = block["sets"][name]
        rows.append((label, colour, r["balanced_accuracy"], r["accuracy_ci95"], r["accuracy"]))
    if enc:
        for variant, res in enc["variants"].items():
            if which == "check1":
                r = res["check1"][fam]
            else:
                accs = [s["check2"][fam]["sets"]["emb"] for s in res["seeds"].values()]
                r = {**accs[0], "balanced_accuracy": float(np.mean([a["balanced_accuracy"] for a in accs]))}
            rows.append((f"encoder {variant}", ENCODER, r["balanced_accuracy"], r["accuracy_ci95"], r["accuracy"]))
    return rows, block["majority_rate"]


def retrieval_chart(check, enc, cfg, tag, path, families) -> None:
    fig, axes = plt.subplots(len(families), 2, figsize=(11, 3.75 * len(families)), sharey=True, squeeze=False)
    for i, fam in enumerate(families):
        for j, (which, title) in enumerate(
            (("check1", "1  leave one kitchen out (pretrain)"), ("check2", "2  unseen instances / kitchens (target)"))
        ):
            ax = axes[i, j]
            rows, majority = retrieval_rows(check, enc, fam, which, tag, cfg["retrieval_sets"])
            x = np.arange(len(rows))
            ax.bar(x, [r[2] for r in rows], color=[r[1] for r in rows], width=0.7)
            ax.axhline(majority, color="k", ls=":", lw=1)
            ax.text(len(rows) - 0.5, majority + 0.02, "commonest type", ha="right", fontsize=7)
            ax.set_xticks(x, [r[0] for r in rows], rotation=35, ha="right", fontsize=8)
            ax.set_title(f"{families[fam]}\n{title}", fontsize=9)
            ax.set_ylim(0, 1.05)
            if j == 0:
                ax.set_ylabel("balanced accuracy of the retrieved action type", fontsize=8)
    fig.suptitle("Check 1 and 2: grey = plan only, blue = descriptor, orange = learned encoder", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def angle_chart(check, cfg, tag, path, families) -> None:
    fig, axes = plt.subplots(1, len(families), figsize=(5.5 * len(families), 4), sharey=True, squeeze=False)
    for ax, fam in zip(axes[0], families):
        block = check["families"][fam]["check2"][tag]["sets"]
        width = 0.38
        names = list(cfg["retrieval_sets"].items())
        x = np.arange(len(names))
        for off, key, colour in ((-width / 2, "closing", "#4c9f70"), (width / 2, "motion", "#b04a8c")):
            vals = [block[n][key]["median_deg"] or 0 for _, (n, _) in names]
            ax.bar(x + off, vals, width=width, color=colour, label=f"{key} (median angle to the true one)")
        ax.set_xticks(x, [n for n, _ in names], rotation=35, ha="right", fontsize=8)
        ax.set_title(families[fam] + " - label of the nearest neighbour, target queries", fontsize=9)
        ax.set_ylabel("degrees", fontsize=8)
    axes[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def predict_chart(check, enc, cfg, tag, path, families) -> None:
    moment = cfg["predict_moment"]
    fig, axes = plt.subplots(len(families), 3, figsize=(13, 3.5 * len(families)), squeeze=False)
    sets = cfg["predict_sets"]
    for i, fam in enumerate(families):
        block = check["families"][fam]["check3"][f"{tag}_m{moment}"]
        ref = block["reference"]
        for j, (key, title, unit) in enumerate(
            (
                ("closing", "closing line at contact", "median angle error (deg)"),
                ("motion", "motion after contact", "median angle error (deg)"),
                ("type_accuracy", "action type", "accuracy"),
            )
        ):
            ax = axes[i, j]
            labels, vals, colours = [], [], []
            if key == "closing":
                labels, vals, colours = ["unchanged"], [ref["closing_unchanged"]["median_deg"]], [CONTROL]
            elif key == "motion":
                labels, vals, colours = ["mean direction"], [ref["motion_mean_direction"]["median_deg"]], [CONTROL]
            else:
                labels, vals, colours = ["commonest"], [ref["type_majority"]], [CONTROL]
            for label, (name, colour) in sets.items():
                best = None
                for method, r in block["sets"][name].items():
                    v = r["type_accuracy"] if key == "type_accuracy" else r[key]["median_deg"]
                    if v is not None and (best is None or (v > best if key == "type_accuracy" else v < best)):
                        best = v
                labels.append(label), vals.append(best if best is not None else 0), colours.append(colour)
            ax.bar(np.arange(len(vals)), vals, color=colours, width=0.7)
            ax.set_xticks(np.arange(len(vals)), labels, rotation=35, ha="right", fontsize=7)
            ax.set_title(f"{families[fam].split(' (')[0]}: {title}", fontsize=8)
            ax.set_ylabel(unit, fontsize=7)
    fig.suptitle(
        f"Check 3: from the approach moment t0-{20 if moment == 0 else 10} to the contact (best of kNN / ridge / MLP, "
        "fitted on pretrain, scored on target)",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()
    cfg = load_config(REPO / args.config if not Path(args.config).is_absolute() else args.config, args.set)
    work = Path(os.environ.get("W", DEFAULT_WORK_DIR))
    check, enc = load(work / cfg["check"] / "results.json"), load(work / cfg["encoder"] / "results.json")
    tag = check["radius"]["chosen"]
    out = REPO / cfg["out"] if not Path(cfg["out"]).is_absolute() else Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    families, prefix = cfg.get("families", FAMILY_NAMES), cfg.get("prefix", "")
    retrieval_chart(check, enc, cfg, tag, out / f"{prefix}check12_retrieval.png", families)
    angle_chart(check, cfg, tag, out / f"{prefix}check2_angles.png", families)
    predict_chart(check, enc, cfg, tag, out / f"{prefix}check3_prediction.png", families)
    print(out)


if __name__ == "__main__":
    main()
