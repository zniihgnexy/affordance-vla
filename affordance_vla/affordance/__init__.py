"""The affordance module: dense maps, 3D points, sparse interaction records, decoding, metrics, overlays (AFFO-52).

Independent of starVLA, RoboCasa, robosuite and MuJoCo (a test imports it in a fresh interpreter and checks). Needs only
numpy (and scipy, and OpenCV for overlays). Simulator and VLA adapters live outside this package.
"""

from affordance_vla.affordance.decode import DecodeConfig, decode_maps
from affordance_vla.affordance.record import SCHEMA, Record
from affordance_vla.affordance.schema import BACKGROUND, IGNORE, Camera, PointMap, ViewMap

__all__ = ["BACKGROUND", "IGNORE", "SCHEMA", "Camera", "DecodeConfig", "PointMap", "Record", "ViewMap", "decode_maps"]
