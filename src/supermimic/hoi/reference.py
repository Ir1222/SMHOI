"""Validated read-only reference motion shared by training and viewing."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np

ROBOT_NUMERIC = (
    "joint_pos",
    "joint_vel",
    "body_pos_w",
    "body_quat_w",
    "body_lin_vel_w",
    "body_ang_vel_w",
)
ROBOT_FIELDS = ROBOT_NUMERIC + ("joint_names", "body_names", "fps")
OBJECT_SOURCE = {
    "object_pos_w": "box_pos_w",
    "object_quat_w": "box_quat_w",
    "object_contact": "object_contact",
}
FIELDS = ROBOT_FIELDS + tuple(OBJECT_SOURCE)
TIME_FIELDS = ROBOT_NUMERIC + tuple(OBJECT_SOURCE)


def sha256(path: str | Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def array_info(a: np.ndarray) -> dict:
    return {
        "shape": list(a.shape),
        "dtype": a.dtype.str,
        "bytes_sha256": hashlib.sha256(a.tobytes(order="C")).hexdigest(),
    }


def validate_arrays(a: dict) -> dict:
    if set(a) != set(FIELDS):
        raise ValueError(f"Expected minimal fields {FIELDS}; got {tuple(a)}")
    n = len(a["joint_pos"])
    shapes = {
        "joint_pos": (n, 29),
        "joint_vel": (n, 29),
        "body_pos_w": (n, 30, 3),
        "body_quat_w": (n, 30, 4),
        "body_lin_vel_w": (n, 30, 3),
        "body_ang_vel_w": (n, 30, 3),
        "joint_names": (29,),
        "body_names": (30,),
        "fps": (1,),
        "object_pos_w": (n, 3),
        "object_quat_w": (n, 4),
        "object_contact": (n,),
    }
    for k, shape in shapes.items():
        if a[k].shape != shape:
            raise ValueError(f"{k}: invalid shape {a[k].shape}, expected {shape}")
        if k.endswith("_names"):
            if a[k].dtype.kind != "U" or len(set(a[k].tolist())) != len(a[k]):
                raise ValueError(f"{k}: expected unique Unicode names")
        elif not np.isfinite(a[k]).all():
            raise ValueError(f"{k}: nonfinite values")
    for k in ROBOT_NUMERIC + ("object_pos_w", "object_quat_w"):
        if a[k].dtype.kind != "f":
            raise ValueError(f"{k}: expected floating point")
    if n != 840 or a["fps"][0] != 50:
        raise ValueError("This HDMI contract requires 840 frames at 50 Hz")
    if a["object_contact"].dtype != np.dtype(bool):
        raise ValueError("Desired contact must retain source bool dtype")
    if "pelvis" not in a["body_names"]:
        raise ValueError("Missing pelvis root")
    errors = {}
    for k in ("body_quat_w", "object_quat_w"):
        errors[k] = float(np.max(np.abs(np.linalg.norm(a[k].astype(float), axis=-1) - 1)))
        if errors[k] > 1e-5:
            raise ValueError(f"{k}: quaternion norm error {errors[k]} exceeds 1e-5")
    return {
        "frame_count": n,
        "fps": 50,
        "last_sample_time_s": (n - 1) / 50,
        "sample_coverage_s": n / 50,
        "quaternion_order": "wxyz",
        "max_quaternion_norm_error": errors,
        "quaternions_rewritten": False,
    }


@dataclass(frozen=True)
class ReferenceWindow:
    indices: np.ndarray
    valid: np.ndarray
    arrays: dict


class ReferenceClip:
    """Read-only access to the processed artifact, with explicit terminal-window masks."""

    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        self.manifest = json.loads((self.path.parent / "reference_manifest.json").read_text())
        if self.manifest["kind"] != "minimal_hoi_motion_reference":
            raise ValueError("Not a processed Part B reference manifest")
        if sha256(self.path) != self.manifest["sha256"]:
            raise ValueError("Processed reference hash mismatch")
        with np.load(self.path, allow_pickle=False) as z:
            arrays = {k: z[k].copy() for k in z.files}
        validate_arrays(arrays)
        for k, a in arrays.items():
            if array_info(a) != self.manifest["fields"][k]:
                raise ValueError(f"Array manifest mismatch: {k}")
            a.flags.writeable = False
        self.arrays = MappingProxyType(arrays)
        self.n_frames = len(arrays["joint_pos"])
        self.fps = float(arrays["fps"][0])

    def _check_index(self, index: int) -> None:
        if not isinstance(index, (int, np.integer)) or not 0 <= index < self.n_frames:
            raise IndexError(f"Frame outside [0, {self.n_frames - 1}]: {index}")

    def frame(self, index: int) -> dict:
        self._check_index(index)
        return {k: self.arrays[k][index] for k in TIME_FIELDS}

    def future_window(self, start: int, offsets) -> ReferenceWindow:
        """Edge-pad for inspection; valid=False padding must never represent transitions."""
        self._check_index(start)
        offsets = np.asarray(offsets)
        if offsets.ndim != 1 or offsets.dtype.kind not in "iu" or np.any(offsets < 0):
            raise ValueError("Offsets must be a 1D nonnegative integer array")
        # Avoid integer overflow even for huge unsigned offsets.
        valid = offsets <= self.n_frames - 1 - start
        indices = start + np.minimum(offsets, self.n_frames - 1 - start).astype(np.int64)
        return ReferenceWindow(indices, valid, {k: self.arrays[k][indices] for k in TIME_FIELDS})
