"""Test-set variants of the AFFO-16 evaluation (AFFO-62, S4-0): swap or rescale the object an episode manipulates,
or the cabinet handle model, while the seed keeps the kitchen.

`rc365_eval.CONDITIONS` (A, B, C) is not touched. A `Variant` names a base condition (`A` or `B`) and, on top of it,
  instance      the manipulated object is this model (e.g. `objaverse/mug/mug_8`) instead of the sampled one;
  object_scale  the manipulated object is stretched by these factors (x, y, z of its own frame);
  handles       the cabinet style's handle model is replaced by one of these (picked by the episode seed);
  handle_scale  the cabinet handles are stretched by these factors (x, depth, length; the depth factor is kept at 1).
Every variant draws the SAME random numbers as its base condition: the sampler runs as usual and its result is then
replaced, so one seed gives the same kitchen layout, style, robot pose and (up to what the object's size changes in
the placement) the same object pose under every variant of a platform. Nothing is patched until a variant env that asks
for it is built, so a run without variants behaves as before.

`VariantEnv` wraps the gym environment (reset/step/close pass through) and calls an optional recorder after every
observation (affordance_vla.sim.rc365_gallery). Needs the robocasa365 environment (envs/server/robocasa365_env.sh).
"""
from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from affordance_vla.config import load_config
from affordance_vla.sim.rc365_episodes import instance_key

HANDLE = re.compile(r"^CabinetHandle\d+$")


@dataclass(frozen=True)
class Variant:
    name: str                              # cell name within the platform, e.g. "tall_thin"
    platform: str                          # "M" or "D"
    task: str
    category: str | None                   # category of the manipulated object ("mug"); None for drawers
    base: str = "A"                        # key of rc365_eval.CONDITIONS
    instance: str | None = None
    object_scale: tuple[float, float, float] | None = None
    handles: tuple[str, ...] = ()
    handle_scale: tuple[float, float, float] | None = None

    @property
    def label(self) -> str:
        """The `condition` field of an episode record."""
        return f"{self.platform}_{self.name}"

    @property
    def is_plain(self) -> bool:
        return not (self.instance or self.object_scale or self.handles or self.handle_scale)

    def handle_for(self, seed: int) -> str | None:
        """The handle model of the episode with this seed (a fixed function of the seed), or None."""
        return self.handles[seed % len(self.handles)] if self.handles else None


def _triple(value: Any) -> tuple[float, float, float] | None:
    if value is None:
        return None
    if len(value) != 3:
        raise ValueError(f"a scale has three factors, got {value!r}")
    return tuple(float(x) for x in value)  # type: ignore[return-value]


def parse_variants(config: dict[str, Any]) -> list[Variant]:
    """The cells of a conditions config (`platforms: {M: {task, category, cells: {name: {...}}}}`) as variants."""
    out = []
    for platform, spec in config["platforms"].items():
        for name, cell in spec["cells"].items():
            unknown = set(cell) - {"base", "instance", "scale", "handles", "handle_scale"}
            if unknown:
                raise ValueError(f"{platform}/{name}: unknown keys {sorted(unknown)}")
            bad = [h for h in cell.get("handles", []) if not HANDLE.match(h)]
            if bad:
                raise ValueError(f"{platform}/{name}: {bad} are not CabinetHandleNNN models")
            out.append(Variant(
                name=name, platform=platform, task=spec["task"], category=spec.get("category"),
                base=cell.get("base", "A"), instance=cell.get("instance"), object_scale=_triple(cell.get("scale")),
                handles=tuple(cell.get("handles", ())), handle_scale=_triple(cell.get("handle_scale")),
            ))
    labels = [v.label for v in out]
    if len(set(labels)) != len(labels):
        raise ValueError(f"cell names repeat: {labels}")
    return out


def load_variants(path: Path | str, only: list[str] | None = None) -> list[Variant]:
    """Variants of a conditions file; `only` keeps the cells with these labels (e.g. ["M_seen", "D_seen"]), in order."""
    variants = parse_variants(load_config(path))
    if only is None:
        return variants
    by_label = {v.label: v for v in variants}
    missing = [label for label in only if label not in by_label]
    if missing:
        raise KeyError(f"no such cells: {missing}; the file has {sorted(by_label)}")
    return [by_label[label] for label in only]


def scaled(scale: float | list[float], factors: tuple[float, float, float]) -> list[float]:
    """An object's mesh scale (a number or three) multiplied by per-axis factors."""
    base = [float(scale)] * 3 if isinstance(scale, (int, float)) else [float(x) for x in scale]
    return [b * f for b, f in zip(base, factors)]


def swap_handle(style: dict[str, Any], handle: str) -> dict[str, Any]:
    """A copy of a kitchen style whose cabinet handle model (every `CabinetHandleNNN` entry) is `handle`."""
    style = {key: (dict(value) if isinstance(value, dict) else value) for key, value in style.items()}
    cabinet = style.get("cabinet")
    if not isinstance(cabinet, dict):
        raise ValueError("the style has no cabinet section with named configurations")
    swapped = 0
    for key, entries in cabinet.items():
        if isinstance(entries, list):
            cabinet[key] = [handle if HANDLE.match(str(e)) else e for e in entries]
            swapped += sum(bool(HANDLE.match(str(e))) for e in entries)
    if not swapped:
        raise ValueError("the style names no CabinetHandle model to replace")
    return style


def style_handle(style: dict[str, Any]) -> str | None:
    """The CabinetHandle model a style names (the first entry), or None."""
    cabinet = style.get("cabinet")
    for entries in (cabinet.values() if isinstance(cabinet, dict) else []):
        for entry in entries if isinstance(entries, list) else []:
            if HANDLE.match(str(entry)):
                return str(entry)
    return None


class _State:
    """What the patches read: the variant of the episode being built, and what they applied (reported per episode)."""

    def __init__(self) -> None:
        self.variant: Variant | None = None
        self.seed: int | None = None
        self.applied: dict[str, Any] = {}


STATE = _State()
_INSTALLED: set[str] = set()
_STYLE_DIR: Path | None = None


def _patch_style_loading() -> None:
    """Make the kitchen arena read a style file whose handle is the variant's (or just note the style's own)."""
    import robocasa.models.scenes.kitchen_arena as arena

    if "style" in _INSTALLED:
        return
    original = arena.get_style_path

    def patched(style_id: Any) -> str:
        path = original(style_id=style_id)
        style = yaml.safe_load(Path(path).read_text())
        variant = STATE.variant
        own = style_handle(style)
        handle = variant.handle_for(STATE.seed or 0) if variant else None
        STATE.applied.update(handle_style=own, handle_asked=handle)
        if not handle or handle == own:
            return path
        global _STYLE_DIR
        _STYLE_DIR = _STYLE_DIR or Path(tempfile.mkdtemp(prefix="s4_0_styles_"))
        out = _STYLE_DIR / f"{Path(path).stem}_{handle}.yaml"
        if not out.exists():
            out.write_text(yaml.safe_dump(swap_handle(style, handle)))
        return str(out)

    arena.get_style_path = patched
    _INSTALLED.add("style")


def _patch_handle_scale() -> None:
    """Stretch every mesh handle after RoboCasa has sized it to its panel (width x, length z; depth is kept)."""
    from robocasa.models.fixtures import handles

    if "handle_scale" in _INSTALLED:
        return
    for cls in (handles.VisualMeshElongatedHandle, handles.VisualMeshKnobHandle):
        original = cls._create_handle

        def patched(self, _original=original):
            _original(self)
            variant = STATE.variant
            if variant and variant.handle_scale:
                self.set_scale(list(variant.handle_scale))

        cls._create_handle = patched
    _INSTALLED.add("handle_scale")


def _patch_object_sampling(env: Any) -> None:
    """Replace the manipulated object after the sampler has chosen (and used the random numbers) as usual."""
    from robocasa.models.objects.kitchen_object_utils import sample_kitchen_object_helper

    original = env.sample_object

    def sample_object(groups, *args, **kwargs):
        mjcf_kwargs, info = original(groups, *args, **kwargs)
        variant = STATE.variant
        if variant is None or str(info.get("cat")) != variant.category:
            return mjcf_kwargs, info
        if variant.instance:
            path = _instance_path(variant.category, variant.instance)
            mjcf_kwargs, info = sample_kitchen_object_helper(
                path, rng=env.rng, obj_registries=env.obj_registries, split=None,
            )
            info = {**info, "split": None}
        if variant.object_scale:
            mjcf_kwargs["scale"] = scaled(mjcf_kwargs["scale"], variant.object_scale)
        STATE.applied.update(instance=instance_key(info["mjcf_path"]), object_scale=mjcf_kwargs["scale"])
        return mjcf_kwargs, info

    env.sample_object = sample_object


def _instance_path(category: str, key: str) -> str:
    """The model.xml path of the instance `key` ('objaverse/mug/mug_8') among the category's registered models."""
    from affordance_vla.sim.robocasa365 import category_instances

    for registry in category_instances(category).values():
        for path in registry["all"]:
            if instance_key(path) == key:
                return str(path)
    raise KeyError(f"{key} is not a registered {category} instance")


class VariantEnv:
    """A gym env of a variant: `reset(seed=...)` builds the variant's scene, `describe()` says what was built."""

    def __init__(self, variant: Variant, recorder: Any = None) -> None:
        from affordance_vla.sim.rc365_eval import make_env

        self.variant, self.recorder = variant, recorder
        if variant.handles or variant.category is None:  # fixture platforms always note the style's handle
            _patch_style_loading()
        if variant.handle_scale:
            _patch_handle_scale()
        self.env = make_env(variant.task, variant.base)
        if variant.category and (variant.instance or variant.object_scale):
            _patch_object_sampling(self.raw)

    def reset(self, seed: int | None = None, options: Any = None):
        STATE.variant, STATE.seed, STATE.applied = self.variant, seed, {}
        obs, info = self.env.reset(seed=seed, options=options)
        if self.recorder is not None:
            self.recorder.on_reset(self, seed, obs)
        return obs, info

    def step(self, action: dict):
        result = self.env.step(action)
        if self.recorder is not None:
            self.recorder.on_step(self, result[0])
        return result

    @property
    def raw(self) -> Any:
        """The robocasa environment inside the gym wrappers."""
        return self.env.unwrapped.env

    def describe(self) -> dict[str, Any]:
        """What the last reset built: the variant, the object instance and scale, the handle the style names."""
        inner = self.raw
        objects = {
            str(cfg["name"]): instance_key(cfg["info"]["mjcf_path"])
            for cfg in inner.object_cfgs if cfg.get("info", {}).get("cat")
        }
        applied = dict(STATE.applied)
        if "handle_style" in applied:
            applied["handle"] = applied["handle_asked"] or applied["handle_style"]
        return {"variant": self.variant.label, "objects": objects, **applied}

    def close(self) -> None:
        self.env.close()

    def __getattr__(self, name: str) -> Any:  # inner / unwrapped / observation_space ... of the gym env
        return getattr(self.env, name)
