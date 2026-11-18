"""Physical and source identity for exact clean training resume."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path
import numpy as np
from supermimic.hoi.assets import SCENE, REFERENCE_SHA256
from supermimic.hoi.asset_manifest import load_runtime_manifest
from supermimic.hoi.reference import sha256

PACKAGE = Path(__file__).resolve().parents[1]


def profile_manifest():
    return load_runtime_manifest()


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def physical_identity(manifest, reference, guard):
    return {
        "scene_sha256": sha256(SCENE),
        "reference_sha256": reference.manifest["sha256"],
        "solver": guard.identity,
        "code_sha256": digest_json(
            {str(p.relative_to(PACKAGE)): sha256(p) for p in sorted(PACKAGE.rglob("*.py"))}
        ),
        "physics_dt": 0.005,
        "decimation": 4,
        "iterations": 50,
        "ls_iterations": 20,
        "dependencies": {
            n: version(n) for n in ("torch", "numpy", "mjlab", "mujoco", "mujoco-warp", "warp-lang")
        },
    }


def validate_reference_binding(reference):
    if reference.manifest["sha256"] != REFERENCE_SHA256:
        raise ValueError("The default scene requires the pinned refined reference")


def compiled_model_identity(env):
    """Fingerprint compiled native Robot, Box, support, actuator and solver data."""
    model = env.sim.mj_model
    arrays = {}
    for name in dir(model):
        value = getattr(model, name)
        if isinstance(value, np.ndarray):
            arrays[name] = {
                "shape": list(value.shape),
                "dtype": str(value.dtype),
                "sha256": hashlib.sha256(value.tobytes()).hexdigest(),
            }
    options = {}
    for name in dir(model.opt):
        value = getattr(model.opt, name)
        if isinstance(value, (int, float)):
            options[name] = value
        elif isinstance(value, np.ndarray):
            options[name] = value.tolist()
    # Also covers per-world support origins expanded in the native Warp model.
    from supermimic.hoi.training_checkpoint import warp_arrays

    origins = {
        key: env.sim.model.__getattr__(key).cpu().tolist() for key in ("body_pos", "geom_pos")
    }
    return {
        "compiled_arrays_sha256": digest_json(arrays),
        "options": options,
        "world_origins_sha256": digest_json(origins),
        "native_workspace_schema": {
            k: [list(v.shape), str(v.dtype)] for k, v in warp_arrays(env.sim.wp_data).items()
        },
    }
