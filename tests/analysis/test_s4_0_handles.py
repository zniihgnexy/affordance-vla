"""AFFO-62: handle models of the demonstrations versus the registry."""
from __future__ import annotations

import json
from pathlib import Path

from affordance_vla.analysis import s4_0_handles as sh


def make_robocasa(root: Path) -> Path:
    plan = (("train", (11, 12), ("CabinetHandle002", "CabinetHandle005")), ("test", (3,), ("CabinetHandle010",)))
    for folder, ids, handles in plan:
        (root / f"models/assets/scenes/kitchen_styles/{folder}").mkdir(parents=True, exist_ok=True)
        for i, h in zip(ids, handles):
            (root / f"models/assets/scenes/kitchen_styles/{folder}/style{i:03d}.yaml").write_text(
                f"cabinet:\n  default: [gentex001, {h}]\n")
    (root / "models/fixtures").mkdir(parents=True)
    (root / "models/fixtures/cabinet_panels.py").write_text(
        'REG = {\n    "CabinetHandle002": "a",\n    "CabinetHandle005": "b",\n    "CabinetHandle010": "c",\n'
        '    "flat": "d",\n}\n')
    return root


def make_bundle(root: Path, split: str, styles: list) -> None:
    lerobot = root / f"{split}/20250101/OpenDrawer/20250101/lerobot"
    for i, style in enumerate(styles):
        folder = lerobot / f"extras/episode_{i:06d}"
        folder.mkdir(parents=True)
        (folder / "ep_meta.json").write_text(json.dumps({"style_id": style}))


def test_style_file_follows_the_test_train_split_of_style_ids() -> None:
    assert sh.style_file(Path("r"), 3).parts[-2:] == ("test", "style003.yaml")
    assert sh.style_file(Path("r"), 12).parts[-2:] == ("train", "style012.yaml")


def test_handle_stats_counts_demo_handles_and_lists_registered_models_never_shown(tmp_path) -> None:
    rc = make_robocasa(tmp_path / "rc")
    data = tmp_path / "data"
    make_bundle(data, "pretrain", [11, 11, 12])
    make_bundle(data, "target", [3])
    stats = sh.handle_stats(data, "OpenDrawer", rc)
    assert stats["pretrain_counts"] == {"CabinetHandle002": 2, "CabinetHandle005": 1}
    assert stats["target_counts"] == {"CabinetHandle010": 1}
    assert stats["registered"] == ["CabinetHandle002", "CabinetHandle005", "CabinetHandle010"]
    assert stats["heldout"] == ["CabinetHandle010"]
