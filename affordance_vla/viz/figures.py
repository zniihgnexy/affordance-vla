"""The figures of the stage-2 notebook, by name. One registry: the notebook and the script that writes the PNGs call
`make(name, bundle)`, so a figure is defined once. Needs only the data bundle (no NAS, no GPU, no simulator)."""

from __future__ import annotations

from pathlib import Path

from affordance_vla.viz import style
from affordance_vla.viz.bundle import Bundle, Frame
from affordance_vla.viz.curves import curves_figure, selection_curves_figure
from affordance_vla.viz.errors_fig import category_figure, cdf_figure, failure_figure, gallery_figure
from affordance_vla.viz.injection import edit_effect_figure, gain_figure, routes_figure
from affordance_vla.viz.layers_fig import layers_figure
from affordance_vla.viz.overview import overview_figure
from affordance_vla.viz.scene3d import scene_figure, scene_html
from affordance_vla.viz.supervision import CLASSES, cell_classes, supervision_figure

CLOSE_M = 0.22  # half-width of the close 3D views (the wide one is the module default, 0.5 m)
EDIT_PICKS = [0, 1, 3]  # snapshots of the edit-effect figure (OpenDrawer, OpenCabinet, PickPlace)


def frame_of(b: Bundle, kind: str) -> Frame:
    return next(f for f in b.main_frames() if f.role["type"] == kind)


def supervision_frame(b: Bundle) -> Frame:
    """The sample that shows every supervision class (a left-out template faucet, an object without a template)."""
    for f in b.frames.values():
        c = cell_classes(f)
        if all((c == k).any() for k in range(len(CLASSES))):
            return f
    return b.main_frames()[0]


def _types(b: Bundle) -> list[str]:
    return [f.role["type"] for f in b.main_frames()]


def registry(b: Bundle) -> dict:
    """name -> function(bundle) -> matplotlib figure, in the order the notebook shows them."""
    reg = {
        "overview": lambda b: overview_figure(b.main_frames()[0], b.params),
        "supervision": lambda b: supervision_figure(supervision_frame(b)),
    }
    for t in _types(b):
        reg[f"layers_{t}"] = lambda b, t=t: layers_figure(frame_of(b, t))
    reg["scene_drawer_close"] = lambda b: scene_figure(frame_of(b, "drawer_handle"), box_m=CLOSE_M)
    reg["scene_drawer_wide"] = lambda b: scene_figure(frame_of(b, "drawer_handle"))
    reg["scene_object_close"] = lambda b: scene_figure(frame_of(b, "object"), box_m=CLOSE_M)
    reg |= {
        "error_cdf": lambda b: cdf_figure(b.rows),
        "error_categories": lambda b: category_figure(b.rows),
        "error_failures": lambda b: failure_figure(b.rows),
        "gallery": lambda b: gallery_figure(b),
        "curves": curves_figure,
        "curves_selection": selection_curves_figure,
        "routes": lambda b: routes_figure(),
        "edit_effect": lambda b: edit_effect_figure(b.q7(), b.main_frames()[0].cameras, EDIT_PICKS),
        "edit_gain": lambda b: gain_figure(b.q7()),
    }
    return reg


def make(name: str, b: Bundle):
    style.setup()
    return registry(b)[name](b)


def render_all(b: Bundle, out: Path | str, html: bool = True) -> dict[str, Path]:
    """Write every figure as `<out>/<NN>_<name>.png` (and the drawer scene as HTML); returns the paths."""
    out = Path(out)
    paths = {}
    for k, (name, fn) in enumerate(registry(b).items(), 1):
        style.setup()
        paths[name] = style.save(fn(b), out / f"{k:02d}_{name}.png")
    if html:
        scene_html(frame_of(b, "drawer_handle"), out / "scene3d_drawer_interactive.html")
        paths["scene3d_html"] = out / "scene3d_drawer_interactive.html"
    return paths
