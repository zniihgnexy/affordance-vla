"""Put another object into the scene file of a demonstration (AFFO-63, S4-1, round 3; xml only, no simulator).

A rebuilt scene (`env.reset()` of the episode's meta data) is NOT the demonstration's scene: appliances and other
fixtures are placed again (measured on a CoffeeSetupMug scene: the coffee machine 13 cm and the toaster 43 cm from where
they stand in the demonstration), and the scene file it writes lacks the demonstration's compiler attributes (the mug
weighs 0.196 kg instead of 0.0156 kg). A gripper path that was recorded for the demonstration's scene misses the machine
there. Counterfactuals of type (a) therefore keep the demonstration's scene file and take only the swapped object
(its bodies and the assets they use) from the rebuilt one.
"""

from __future__ import annotations

import copy
import re
import xml.etree.ElementTree as ET

HANDLE = re.compile(r"CabinetHandle\d+")
ASSETS = ("mesh", "material", "texture")


def _parents(root: ET.Element) -> dict[ET.Element, ET.Element]:
    return {child: parent for parent in root.iter() for child in parent}


def _body(root: ET.Element, name: str) -> ET.Element | None:
    return next((b for b in root.iter("body") if b.get("name") == name), None)


def _used(root: ET.Element, geoms) -> dict[str, set[str]]:
    """Names of the meshes, materials and textures that `geoms` (of the scene `root`) use."""
    geoms = list(geoms)
    meshes = {g.get("mesh") for g in geoms if g.get("mesh")}
    materials = {g.get("material") for g in geoms if g.get("material")}
    textures = {m.get("texture") for m in root.iter("material") if m.get("name") in materials and m.get("texture")}
    return {"mesh": meshes, "material": materials, "texture": textures}


def handle_bodies(xml: str) -> list[str]:
    """Names of the bodies that carry a cabinet handle model (a geom with a `CabinetHandleNNN` mesh)."""
    root = ET.fromstring(xml)
    return [
        b.get("name") for b in root.iter("body") if any(HANDLE.search(g.get("mesh") or "") for g in b.findall("geom"))
    ]


def transplant(source_xml: str, new_xml: str, bodies: list[str]) -> str:
    """`source_xml` with each body of `bodies` (and the assets only it used) replaced by the body of the same name of
    `new_xml` (with the assets that one uses). Everything else, the compiler and option attributes, the robot, the
    fixtures and their positions, stays the source's. Raises `KeyError` if a body is missing from either scene."""
    source, new = ET.fromstring(source_xml), ET.fromstring(new_xml)
    asset, new_asset = source.find("asset"), new.find("asset")
    for name in bodies:
        old, fresh = _body(source, name), _body(new, name)
        if old is None or fresh is None:
            raise KeyError(f"body {name!r} is not in both scenes")
        old_geoms = set(old.iter("geom"))
        elsewhere = _used(source, [g for g in source.iter("geom") if g not in old_geoms])
        gone = _used(source, old_geoms)
        for tag in ASSETS:  # the assets only the old body used
            for element in list(asset.findall(tag)):
                if element.get("name") in gone[tag] and element.get("name") not in elsewhere[tag]:
                    asset.remove(element)
        have = {(e.tag, e.get("name")) for e in asset}
        for tag, names in _used(new, fresh.iter("geom")).items():
            for element in new_asset.findall(tag):
                if element.get("name") in names and (tag, element.get("name")) not in have:
                    asset.append(copy.deepcopy(element))
        parent = _parents(source)[old]
        parent.insert(list(parent).index(old), copy.deepcopy(fresh))
        parent.remove(old)
    return ET.tostring(source, encoding="unicode")
