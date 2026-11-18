"""Pinned single-body box, fixed supports and native G1 runtime assets."""

from pathlib import Path
import json
import mujoco
import numpy as np
from supermimic.hoi.assets import SCENE, SCENE_SHA256
from supermimic.hoi.reference import sha256


def validate_manifest(m: dict) -> None:
    if m["schema_version"] != 1 or m["units"]["quaternion"] != "wxyz":
        raise ValueError("Unsupported schema or quaternion order")
    obj = m["object"]
    if obj["joint"] != "free" or not obj["dynamic"] or len(obj["geoms"]) != 1:
        raise ValueError("Expected one free rigid body and one collision box")
    if len({g["name"] for g in obj["geoms"]}) != 1:
        raise ValueError("Duplicate geom name")
    inertia = obj["inertia"]
    if inertia["mass_kg"] <= 0 or np.any(np.asarray(inertia["diagonal_kg_m2"]) <= 0):
        raise ValueError("Nonpositive mass/inertia")
    values = np.asarray(inertia["diagonal_kg_m2"])
    if 2 * values.max() > values.sum():
        raise ValueError("Invalid inertia triangle inequality")
    geoms = obj["geoms"] + [s["geom"] for s in m["supports"]]
    for g in geoms:
        if (
            g["type"] != "box"
            or np.asarray(g["size"]).shape != (3,)
            or np.any(np.asarray(g["size"]) <= 0)
        ):
            raise ValueError("Invalid box half extents")
        for key, shape in [("pos", (3,)), ("quat", (4,)), ("friction", (3,))]:
            a = np.asarray(g[key])
            if a.shape != shape or not np.isfinite(a).all():
                raise ValueError("Invalid geom " + key)
        if abs(np.linalg.norm(g["quat"]) - 1) > 1e-6 or g["condim"] not in (1, 3, 4, 6):
            raise ValueError("Invalid quaternion/condim")
    if len(m["supports"]) != 2 or not all(s["fixed"] for s in m["supports"]):
        raise ValueError("Expected two fixed supports")
    for s in m["supports"]:
        if (
            np.asarray(s["root_pos_world"]).shape != (3,)
            or abs(np.linalg.norm(s["root_quat_wxyz"]) - 1) > 1e-6
        ):
            raise ValueError("Invalid support pose")
    for key in ("target_root_m", "eef_offset_wrist_m"):
        if np.asarray(m["contact"][key]).shape != (2, 3):
            raise ValueError("Invalid contact contract")


def _add_geom(body, g):
    keys = (
        "pos",
        "quat",
        "size",
        "friction",
        "solref",
        "solimp",
        "contype",
        "conaffinity",
        "condim",
        "priority",
        "group",
        "margin",
        "gap",
        "solmix",
    )
    return body.add_geom(
        name=g["name"], type=mujoco.mjtGeom.mjGEOM_BOX, **{k: g[k] for k in keys if k in g}
    )


def build_reference_scene(
    m: dict, object_pos, object_quat, origin=(0.0, 0.0, 0.0)
) -> mujoco.MjSpec:
    """Construct one free box and two fixed supports with a shared world offset."""
    validate_manifest(m)
    spec = mujoco.MjSpec()
    offset = np.asarray(origin, dtype=float)
    obj = m["object"]
    b = spec.worldbody.add_body(
        name=obj["name"], pos=np.asarray(object_pos) + offset, quat=object_quat
    )
    b.add_freejoint(name="bread_box_root")
    b.explicitinertial = True
    b.mass = obj["inertia"]["mass_kg"]
    b.ipos = obj["inertia"]["com_pos_root_m"]
    b.iquat = obj["inertia"]["principal_axes_wxyz"]
    b.inertia = obj["inertia"]["diagonal_kg_m2"]
    for g in obj["geoms"]:
        _add_geom(b, g)
    for s in m["supports"]:
        body = spec.worldbody.add_body(
            name=s["name"], pos=np.asarray(s["root_pos_world"]) + offset, quat=s["root_quat_wxyz"]
        )
        _add_geom(body, s["geom"])
    return spec


def load_runtime_manifest(path=SCENE):
    """Verify the fixed scene and installed native robot before constructing either viewer or simulator."""
    from mjlab.asset_zoo.robots.unitree_g1 import g1_constants

    if sha256(path) != SCENE_SHA256:
        raise ValueError("Runtime scene differs from the selected training configuration")
    manifest = json.loads(Path(path).read_text())
    validate_manifest(manifest)
    if sha256(g1_constants.G1_XML) != manifest["robot"]["native_asset"]["sha256"]:
        raise ValueError("Installed native G1 XML differs")
    if sha256(g1_constants.__file__) != manifest["robot"]["constants_sha256"]:
        raise ValueError("Installed native G1 actuator configuration differs")
    return manifest
