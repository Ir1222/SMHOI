"""Read-only cross-repository CPU geometry audit using each installed native scene."""

import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
import torch
from mjlab.asset_zoo.robots import get_g1_robot_cfg
from mjlab.scene import Scene

from supermimic.envs.tracking_env_cfg import SuperMimicEnvCfgArgs, make_env_cfg


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def native_robot():
    return Scene(
        make_env_cfg(SuperMimicEnvCfgArgs(npz_files=[], num_envs=1)).scene, "cpu"
    ).compile()


def robot_rows(model):
    result = {}
    for i in range(model.ngeom):
        name = model.geom(i).name
        if name.startswith("robot/") or name == "terrain":
            result[name] = {
                k: np.asarray(getattr(model, "geom_" + k)[i]).tolist()
                for k in (
                    "type",
                    "pos",
                    "quat",
                    "size",
                    "contype",
                    "conaffinity",
                    "margin",
                    "gap",
                    "friction",
                    "solref",
                    "solimp",
                )
            }
    return result


def measure(model, motion, box, clamp):
    data = mujoco.MjData(model)
    root = model.joint("robot/floating_base_joint").qposadr[0]
    qidx = np.array([model.joint("robot/" + str(n)).qposadr[0] for n in motion["joint_names"]])
    jidx = [model.joint("robot/" + str(n)).id for n in motion["joint_names"]]
    limits = model.jnt_range[jidx]
    center = limits.mean(1)
    half = (
        (limits[:, 1] - limits[:, 0])
        * 0.5
        * get_g1_robot_cfg().articulation.soft_joint_pos_limit_factor
    )
    q = motion["joint_pos"]
    clipped = np.clip(q, center - half, center + half)
    b = int(np.flatnonzero(motion["body_names"] == "pelvis")[0])
    box_joints = [i for i in range(model.njnt) if model.joint(i).name == "box/bread_box_root"]
    maxima = {}
    frames = []
    total_contacts = []
    for f in range(len(q)):
        data.qpos[:] = model.qpos0
        data.qpos[root : root + 3] = motion["body_pos_w"][f, b]
        data.qpos[root + 3 : root + 7] = motion["body_quat_w"][f, b]
        data.qpos[qidx] = clipped[f] if clamp else q[f]
        if box_joints:
            k = model.jnt_qposadr[box_joints[0]]
            data.qpos[k : k + 3] = box["object_pos_w"][f]
            data.qpos[k + 3 : k + 7] = box["object_quat_w"][f]
        mujoco.mj_forward(model, data)
        row = {}
        for c in data.contact:
            if c.dist >= 0:
                continue
            names = sorted(model.geom(int(g)).name for g in (c.geom1, c.geom2))
            if "terrain" in names and any("foot" in n for n in names):
                category = "foot_ground"
            elif any(n.startswith("box/") for n in names) and any(
                "hand" in n or "wrist" in n for n in names
            ):
                category = "hand_box"
            elif all(n.startswith("robot/") for n in names):
                category = "robot_self"
            elif any(n.startswith("robot/") for n in names):
                category = "robot_other"
            else:
                category = "box_support_or_ground"
            depth = -float(c.dist)
            row[category] = max(row.get(category, 0), depth)
            prior = maxima.setdefault(category, {"max_m": 0, "frame": 0, "pair": []})
            if depth > prior["max_m"]:
                prior.update(max_m=depth, frame=f, pair=names)
        frames.append(row)
        total_contacts.append(int(data.ncon))
    changes = np.abs(q - clipped)
    return {
        "categories": maxima,
        "frame0": frames[0],
        "per_frame": frames,
        "contact_counts": total_contacts,
        "soft_limit_factor": get_g1_robot_cfg().articulation.soft_joint_pos_limit_factor,
        "soft_limit_excess_max_rad": float(changes.max()),
        "soft_limit_excess_frames": int(np.any(changes > 1e-6, axis=1).sum()),
        "affected_joints": {
            str(n): float(changes[:, j].max())
            for j, n in enumerate(motion["joint_names"])
            if changes[:, j].max() > 1e-6
        },
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--robot-motion", type=Path, required=True)
    p.add_argument("--export-robot-only", action="store_true")
    p.add_argument("--original-model", type=Path)
    p.add_argument("--reference", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    original = dict(np.load(a.robot_motion, allow_pickle=False))
    robot = native_robot()
    result = {
        "robot_motion_sha256": sha(a.robot_motion),
        "mujoco": mujoco.__version__,
        "measurements": {},
    }
    if a.export_robot_only:
        mujoco.mj_saveModel(robot, str(a.output / "robot_only.mjb"))
        result["robot_geometry"] = robot_rows(robot)
        result["measurements"]["original_robot_raw"] = measure(robot, original, None, False)
        result["measurements"]["original_robot_reset_clipped"] = measure(
            robot, original, None, True
        )
    else:
        from supermimic.hoi.scene import PhysicalSceneCfg, make_physical_env_cfg
        from supermimic.hoi.training_scene import profile_manifest

        old = mujoco.MjModel.from_binary_path(str(a.original_model))
        refined = dict(np.load(a.reference, allow_pickle=False))
        hoi = Scene(
            make_physical_env_cfg(
                PhysicalSceneCfg(num_envs=1), manifest=profile_manifest("refined-single-body")
            ).scene,
            "cpu",
        ).compile()
        result["reference_sha256"] = sha(a.reference)
        result["old_vs_current_robot_geometry_equal"] = robot_rows(old) == robot_rows(robot)
        result["robot_vs_hoi_robot_geometry_equal"] = robot_rows(robot) == robot_rows(hoi)
        result["array_differences"] = {}
        for k, v in original.items():
            if v.dtype.kind in "fiu":
                d = np.abs(v - refined[k])
                result["array_differences"][k] = {
                    "max_abs": float(d.max()),
                    "changed_frames": int(np.any(d > 1e-6, axis=tuple(range(1, d.ndim))).sum()),
                }
            else:
                result["array_differences"][k] = {"equal": bool(np.array_equal(v, refined[k]))}
        for name, m, motion, clip in [
            ("refined_robot_raw", robot, refined, False),
            ("original_hoi_raw", hoi, original, False),
            ("original_hoi_reset_clipped", hoi, original, True),
            ("refined_hoi_raw", hoi, refined, False),
            ("refined_hoi_reset_clipped", hoi, refined, True),
        ]:
            result["measurements"][name] = measure(m, motion, refined, clip)
        assert result["old_vs_current_robot_geometry_equal"]
        assert result["robot_vs_hoi_robot_geometry_equal"]
    assert not torch.cuda.is_initialized()
    (a.output / "geometry.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                **{k: v for k, v in result.items() if k not in ("measurements", "robot_geometry")},
                "measurements": {
                    k: {kk: vv for kk, vv in v.items() if kk not in ("per_frame", "contact_counts")}
                    for k, v in result["measurements"].items()
                },
            }
        )
    )


if __name__ == "__main__":
    main()
