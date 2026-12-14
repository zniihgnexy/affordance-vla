"""Crops of the map images of earlier reports, for the affordance-map report (`report/media/affordance_map_report/earlier/`).

Each crop keeps only the parts that show the map and leaves out headers and footers (they carry the internal stage names and run commands of the earlier
pages). Boxes are in pixels of the original image; sources are under `report/media/`. Run from the repository root:

    python scripts/report/amap_earlier.py
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "report/media"
OUT = SRC / "affordance_map_report/earlier"
INSTANCE_BOX = (0, 200, 2591, 1780)  # instance page: the 3D row and the label / truth camera rows; no header, no footer
CF_BOX = (0, 180, 2709, 1790)  # counterfactual page: camera strips, gripper path, change table and command plot; no header, no footer
SCENE_TOP = (0, 170, 2560)  # scene page: top 3D row, from y = 170, x up to the end of the three panels
SCENE_ROW_H = 780


def crop(rel: str, box: tuple[int, int, int, int]) -> Image.Image:
    return Image.open(SRC / rel).convert("RGB").crop(box)


def stacked(parts: list[Image.Image], gap: int = 40) -> Image.Image:
    w = max(p.width for p in parts)
    canvas = Image.new("RGB", (w, sum(p.height for p in parts) + gap * (len(parts) - 1)), (250, 249, 246))
    y = 0
    for p in parts:
        canvas.paste(p, (0, y))
        y += p.height + gap
    return canvas


def scene_top(rel: str) -> Image.Image:
    return crop(rel, (SCENE_TOP[0], SCENE_TOP[1], SCENE_TOP[2], SCENE_TOP[1] + SCENE_ROW_H))


def make_all() -> dict[str, Image.Image]:
    s4, s52 = "s4_1_category/", "s5_2_category_reg/"
    items = {
        "e1_instance_pass_and_fail": stacked([crop(s4 + "instance_CoffeeSetupMug_mug_4.jpg", INSTANCE_BOX),
                                              crop(s4 + "instance_OpenDrawer_CabinetHandle001.jpg", INSTANCE_BOX)]),
        "e2_handle_template_on_shapes": stacked([scene_top(s4 + f"scene_M_{k}.jpg") for k in ("seen", "tall_thin", "short_wide")]),
        "e3_registration_zoom": crop(s52 + "episode_M_tall_thin_000.jpg", (320, 780, 2480, 1370)),
        "e4_new_demonstration_other_mug": crop(s4 + "cf_cfa_CoffeeSetupMug_0000_mug_14_as_placed.jpg", CF_BOX),
        "e5_generation_table": Image.open(SRC / s4 / "generation_table.jpg").convert("RGB"),
        "e6_shift_on_the_handle": crop(s4 + "cf_cf_CoffeeSetupMug_0000_shift_m_+0.015.jpg", CF_BOX),
        "e7_slide_on_the_drawer": crop(s4 + "cf_cf_OpenDrawer_0000_slide_m_+0.030.jpg", CF_BOX),
        "e8_turn_60_fails": crop(s4 + "cf_fail_cf_CoffeeSetupMug_0000_azimuth_deg_+60.000.jpg", CF_BOX),
        "e9_drawer_template": scene_top(s4 + "scene_D_seen.jpg"),
    }
    return items


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, im in make_all().items():
        im.save(OUT / f"{name}.png")
        print(name, im.size)


if __name__ == "__main__":
    main()
