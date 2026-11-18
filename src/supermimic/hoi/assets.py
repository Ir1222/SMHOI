"""The runtime's fixed scene and reference motion (independent of research outputs)."""

from pathlib import Path

_PACKAGE_ASSETS = Path(__file__).resolve().parents[1] / "runtime_assets/hoi"
DIRECTORY = (
    _PACKAGE_ASSETS
    if _PACKAGE_ASSETS.is_dir()
    else Path(__file__).resolve().parents[3] / "assets/hoi"
)
REFERENCE = DIRECTORY / "reference.npz"
SCENE = DIRECTORY / "scene.json"
REFERENCE_SHA256 = "f6ba446c16e71ab3cffb09ec015ca9a224305f6ac82d01f3631d4d5990a5b5d7"
SCENE_SHA256 = "ad4c9856956dcb333dc07808b8a589b116747147d36bf7622de6a9b6af63179a"
