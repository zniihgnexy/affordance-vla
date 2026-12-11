"""Draw every figure of the running example of the review of 7 - 13 Dec 2026 into report/media/weekly_2026_12_07/example_000/figs/.

Repository root, env `affordance-vla-sim`, no GPU and no server (the example's files are already in report/media/.../example_000/):
    PATH=/opt/anaconda3/envs/affordance-vla-sim/bin:$PATH PYTHONPATH=$PWD:$PWD/scripts/report python scripts/report/build_ex000_figures.py
Static figures are 1800 px wide; interactive 3D figures are exported with headless Chrome (needs Google Chrome). The script stops with an
error if a figure is narrower than 1600 px or if the repainted truth map no longer matches the stored round-trip file.
"""

from __future__ import annotations

import ex000_3d as T3
import ex000_data as X
import ex000_flow as FL
import ex000_r2 as R2
import ex000_scene as SC
import ex000_stats as ST
from ex000_style import export_png
from PIL import Image

MIN_WIDTH = 1600


def main() -> None:
    assert X.check_roundtrip() < 1e-6, "repainted truth map differs from the stored round-trip prediction"
    out = [
        FL.flow_figure(X.FIGS / "fig_0_1_flow.png"),
        SC.scene_figure(X.FIGS / "fig_0_2_scene.png"),
        SC.head2d_figure(X.FIGS / "fig_3_head2d.png"),
        R2.r2_distance_figure(X.FIGS / "fig_9b_distance.png"),
        R2.keyframes_figure(X.FIGS / "fig_9c_keyframes.png")[0],
    ]
    out += [
        getattr(ST, f"{n}_figure")(X.FIGS / f"fig_{n}.png") for n in ("s1_2", "s2_2", "s3_1", "s4_0", "s5_2", "s5_3")
    ]
    interactive = {
        "fig_1_truth_map.png": T3.truth_map_figure,
        "fig_6_r0.png": T3.r0_figure,
        "fig_8_category.png": T3.category_map_figure,
        "fig_9a_paths.png": R2.r2_paths_figure,
        "fig_10a_route_b.png": T3.route_b_figure,
        "fig_11a_route_a.png": T3.route_a_figure,
    }
    out += [export_png(make(), X.FIGS / name) for name, make in interactive.items()]
    for path in out:
        width = Image.open(path).size[0]
        assert width >= MIN_WIDTH, f"{path.name} is {width} px wide"
        print(f"{path.name:24s} {width} px")


if __name__ == "__main__":
    main()
