"""Which keys differ between two resolved configs (AFFO-55: proves that the four interfaces differ only in `plan`). numpy-free."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

IGNORED = ("_source",)  # where the config came from, not a setting


def flatten(config: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """{'a.b.c': value} of a nested mapping; lists are values."""
    out: dict[str, Any] = {}
    for key, value in config.items():
        path = f"{prefix}{key}"
        if isinstance(value, Mapping):
            out.update(flatten(value, path + "."))
        else:
            out[path] = value
    return out


def differences(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    """{'key': (value in a, value in b)} for every key whose value differs or that only one config has (missing = None)."""
    fa, fb = flatten(a), flatten(b)
    keys = sorted(k for k in set(fa) | set(fb) if not k.startswith(IGNORED))
    return {k: (fa.get(k), fb.get(k)) for k in keys if fa.get(k) != fb.get(k)}


def outside_sections(diff: Mapping[str, Any], allowed: tuple[str, ...]) -> list[str]:
    """The differing keys that are not under one of the `allowed` dotted prefixes (or equal to one)."""
    return [k for k in diff if not any(k == p or k.startswith(p + ".") for p in allowed)]
