"""CPU geometry audit of frozen evaluate_suite trajectories; no policy changes.

Reconstructs box/support signed distances, COM support margins and release timing.
Distances describe saved poses, not measured support forces or task success.
"""

import argparse
import itertools
import json
from pathlib import Path

import mujoco
import numpy as np
import torch

from supermimic.hoi.asset_manifest import _add_geom
from supermimic.hoi.contact_validation import actual_contact
from supermimic.hoi.reference import sha256
from supermimic.hoi.training_scene import CALIBRATION, profile_manifest


def rotation(quaternion):
    result = np.empty(9, dtype=np.float64)
    q = np.asarray(quaternion, dtype=np.float64)
    mujoco.mju_quat2Mat(result, q / np.linalg.norm(q))
    return result.reshape(3, 3)


def geometry_model(manifest):
    spec = mujoco.MjSpec()
    box = spec.worldbody.add_body(name="box")
    box.add_freejoint()
    for geom in manifest["object"]["geoms"]:
        _add_geom(box, geom)
    for support in manifest["supports"]:
        body = spec.worldbody.add_body(name=support["name"],
                                      pos=support["root_pos_world"],
                                      quat=support["root_quat_wxyz"])
        _add_geom(body, support["geom"])
    return spec.compile()


def pose_metrics(model, data, manifest, position, quaternion, support):
    data.qpos[:3], data.qpos[3:7] = position, quaternion
    mujoco.mj_forward(model, data)
    geom = support["geom"]
    support_rotation = rotation(support["root_quat_wxyz"])
    support_center = np.asarray(support["root_pos_world"]) + support_rotation @ geom["pos"]
    axes = support_rotation @ rotation(geom["quat"])
    # This audit's XY COM margin applies to horizontal supports only.
    if not np.allclose(axes[:, 2], [0, 0, 1], atol=1e-6):
        raise ValueError("COM projection audit requires horizontal supports")
    box_rotation = rotation(quaternion)
    com = position + box_rotation @ manifest["object"]["inertia"]["com_pos_root_m"]
    local_com = (com - support_center) @ axes
    margin = np.asarray(geom["size"][:2]) - np.abs(local_com[:2])
    vertices = []
    distances = []
    for box_geom in manifest["object"]["geoms"]:
        corners = np.array(list(itertools.product((-1., 1.), repeat=3))) * box_geom["size"]
        corners = corners @ rotation(box_geom["quat"]).T + box_geom["pos"]
        vertices.extend(corners @ box_rotation.T + position)
        distances.append(mujoco.mj_geomDistance(model, data, model.geom(box_geom["name"]).id,
                                              model.geom(geom["name"]).id, 10., None))
    return {
        "com_margin_xy_m": margin.tolist(),
        "com_margin_min_m": float(margin.min()),
        "box_support_signed_distance_m": float(min(distances)),
        "box_lowest_z_m": float(np.min(np.array(vertices)[:, 2])),
        "support_top_z_m": float(support_center[2] + geom["size"][2]),
        "box_upright_cosine": float(box_rotation[2, 2]),
    }


def intervals(frames, flags):
    groups = []
    for frame, flag in zip(frames, flags, strict=True):
        if flag:
            if groups and groups[-1][1] == frame - 1:
                groups[-1][1] = int(frame)
            else:
                groups.append([int(frame), int(frame)])
    return groups


def analyze(evaluation):
    report = json.loads(evaluation.read_text())
    cfg = json.loads((evaluation.parent / "config.json").read_text())
    payload = torch.load(evaluation.parent / "trajectories.pt", map_location="cpu", weights_only=True)
    assert payload["source_checkpoint_sha256"] == report["checkpoint_sha256"]
    assert payload["reference_sha256"] == sha256(Path(cfg["reference"]))
    assert not any(report["optimizer_updates_during_evaluation"].values())
    reference = np.load(cfg["reference"], allow_pickle=False)
    manifest = profile_manifest(cfg["profile"])
    model = geometry_model(manifest)
    data = mujoco.MjData(model)
    # Target is the support nearest the final reference box position.
    target = min(manifest["supports"], key=lambda s: np.linalg.norm(
        np.asarray(s["root_pos_world"][:2]) - reference["object_pos_w"][-1, :2]))
    gate = reference["object_contact"].astype(bool)
    switches = np.flatnonzero(gate[:-1] & ~gate[1:]) + 1
    release = int(switches[-1])
    calibration = json.loads(CALIBRATION.read_text())
    episodes = []
    for episode, summary in zip(payload["episodes"], report["episodes"], strict=True):
        assert episode["start_frame"] == summary["start_frame"]
        transitions = episode["transitions"]
        states = torch.stack([r["next_state"] for r in transitions]).numpy()
        frames = np.arange(episode["start_frame"] + 1, episode["start_frame"] + len(states) + 1)
        contacts = actual_contact(torch.stack([r["force_raw_world"] for r in transitions]).numpy(),
                                  calibration["thresholds_N_LR"], calibration["occupancy_cutoffs_LR"])
        rows = []
        for frame, state, hands in zip(frames, states, contacts["hands"], strict=True):
            position = state[71:74]
            error = position - reference["object_pos_w"][frame]
            rows.append({"frame": int(frame), "time_s": float(frame * .02),
                         "box_position_m": position.tolist(),
                         "box_position_error_m": float(np.linalg.norm(error)),
                         "box_xy_error_m": float(np.linalg.norm(error[:2])),
                         "box_speed_m_s": float(np.linalg.norm(state[78:81])),
                         "desired_contact": bool(gate[frame]), "actual_contact_LR": hands.tolist(),
                         **pose_metrics(model, data, manifest, position, state[74:78], target)})
        release_rows = [r for r in rows if r["frame"] >= release]
        last_hand = max((r["frame"] for r in release_rows if any(r["actual_contact_LR"])), default=None)
        samples = sorted(set([490, 520, 540, 550, 580, 592, 600, 610, 620, 650, 839]
                             + ([] if last_hand is None else [last_hand, last_hand + 1])))
        episodes.append({"start_frame": episode["start_frame"], "end_reason": summary["end_reason"],
                         "steps": len(rows), "last_post_reference_release_hand_contact_frame": last_hand,
                         "target_distance_le_1mm_frame_intervals": intervals(frames, [
                             r["box_support_signed_distance_m"] <= .001 for r in rows]),
                         "post_release_com_outside_fraction": float(np.mean([
                             r["com_margin_min_m"] < 0 for r in release_rows])) if release_rows else None,
                         "snapshots": [r for r in rows if r["frame"] in samples], "records": rows})
    return {"evaluation": str(evaluation), "evaluation_sha256": sha256(evaluation),
            "trajectories_sha256": sha256(evaluation.parent / "trajectories.pt"),
            "checkpoint": report["checkpoint"], "checkpoint_sha256": report["checkpoint_sha256"],
            "actor_updates": report["source_actor_updates"], "target_support": target,
            "reference_release_frame": release,
            "reference_release_geometry": pose_metrics(model, data, manifest,
                reference["object_pos_w"][release], reference["object_quat_w"][release], target),
            "episodes": episodes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"scope": "Saved physical poses and calibrated hand contacts. Box/support distance is "
              "CPU reconstructed geometry, not recorded support force. COM inside the platform is "
              "necessary for static support but is not sufficient to establish task success. "
              "Regional resets cannot establish full-task success.",
              "script_sha256": sha256(Path(__file__)),
              "evaluations": [analyze(path) for path in args.evaluation]}
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"output": str(args.output), "evaluations": len(result["evaluations"])}))


if __name__ == "__main__":
    main()
