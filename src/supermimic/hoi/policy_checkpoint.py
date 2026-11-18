"""Actor-only artifacts and checked inference compatibility with the two selected legacy runs."""

from dataclasses import asdict
from pathlib import Path
import json
import torch
from supermimic.hoi.assets import REFERENCE_SHA256, SCENE_SHA256
from supermimic.hoi.policy import HOIActor
from supermimic.hoi.policy_features import feature_schema
from supermimic.hoi.state_spec import ObjectSpecCfg
from supermimic.world_model.state_spec import StateSpecCfg
from supermimic.hoi.training_safety import finite

POLICY_SCHEMA = "hoi-policy-clean-v1"
TRAINING_SCHEMA = "hoi-training-clean-v1"
LEGACY_SCHEMA = "hoi-training-lifecycle-v2"
LEGACY_SOURCES = {
    "603cc835d265ff7b9db0942c7e8460bcd5d77357640117398b8515d94b4eb0c6": True,
    "7a13581373c85116fd03701fadd5c56c29d573b6d44bfc530f8bceb27fd9ada1": False,
}
LEGACY_PHYSICS = {
    "box_sha256": "e34fb2a2bbb769cd2bb8a9bd488c2c043052d290fdb8deb1cefee120771ec2a5",
    "support_sha256": "be2f474c19e52a0caf1ccaf5287caacf42cde61fd44bb633229ba70eb01e9df7",
    "contact_targets_sha256": "03cc950066f0d3f54eae46495058e329129c35e431ab59f562371f38950fce7a",
    "robot_manifest_sha256": "207832f6d59ea4fc82887e5128bb3ca7c2249c57fb058a5cc60869f4ba5a108b",
}


def inference_contract(identity):
    return {
        "scene_sha256": SCENE_SHA256,
        **{
            k: identity[k]
            for k in (
                "reference_sha256",
                "solver",
                "physics_dt",
                "decimation",
                "iterations",
                "ls_iterations",
                "dependencies",
            )
        },
    }


def policy_payload(
    policy_state, anchor_obs, identity, actor_steps, iteration, source_schema=TRAINING_SCHEMA
):
    return {
        "schema": POLICY_SCHEMA,
        "source_schema": source_schema,
        "features": feature_schema(anchor_obs),
        "identity": inference_contract(identity),
        "actor_steps": actor_steps,
        "iteration": iteration,
        "policy": {k: v.detach().cpu().clone() for k, v in policy_state.items()},
    }


def load_actor(path: Path, device="cpu"):
    """Load with weights_only and mmap; no WM, Critic, Replay or optimizer is constructed."""
    saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    schema = saved.get("schema")
    if schema not in (POLICY_SCHEMA, TRAINING_SCHEMA, LEGACY_SCHEMA):
        raise ValueError(
            "Unsupported checkpoint; expected a clean policy/training checkpoint or a selected legacy run"
        )
    identity = saved["identity"]
    if identity.get("reference_sha256") != REFERENCE_SHA256:
        raise ValueError("Checkpoint reference differs from this runtime")
    anchor = saved["features"].get("anchor_obs", False)
    if saved["features"] != feature_schema(anchor):
        raise ValueError("Checkpoint actor feature contract differs")
    if schema == LEGACY_SCHEMA:
        if LEGACY_SOURCES.get(identity.get("code_sha256")) is not anchor:
            raise ValueError(
                "Legacy inference is supported only for the selected full_v3 and anchor_v1 source versions"
            )
        for key, expected in LEGACY_PHYSICS.items():
            if identity.get(key) != expected:
                raise ValueError("Legacy physical identity differs: " + key)
    elif identity.get("scene_sha256") != SCENE_SHA256:
        raise ValueError("Checkpoint scene differs")
    if schema == POLICY_SCHEMA:
        state, steps, iteration = saved["policy"], saved["actor_steps"], saved["iteration"]
    else:
        config = saved["config"]
        for name, expected in (("state_spec", StateSpecCfg()), ("object_spec", ObjectSpecCfg())):
            # JSON canonicalization accepts equivalent tuple/list serialization.
            if json.dumps(config["world_model"][name], sort_keys=True) != json.dumps(
                asdict(expected), sort_keys=True
            ):
                raise ValueError("Unsupported policy state scales: " + name)
        state = saved["models"]["policy"]
        steps, iteration = saved["optimizer_steps"]["actor"], saved["counters"]["iteration"]
    policy = HOIActor(anchor)
    target = policy.state_dict()
    if state.keys() != target.keys():
        raise ValueError("Actor checkpoint keys differ")
    for key, value in state.items():
        if value.shape != target[key].shape or value.dtype != target[key].dtype:
            raise ValueError("Actor tensor differs: " + key)
    for key, value in policy.named_buffers():
        if not torch.equal(value, state[key]):
            raise ValueError("Actor fixed feature scale differs: " + key)
    finite("Actor checkpoint", state)
    policy.load_state_dict(state, strict=True)
    policy.to(device).eval()
    policy.requires_grad_(False)
    return policy, {
        "schema": schema,
        "identity": inference_contract(identity),
        "actor_steps": steps,
        "iteration": iteration,
        "source_schema": saved.get("source_schema", schema),
        "compatibility": "legacy actor inference in clean runtime"
        if schema == LEGACY_SCHEMA
        else "clean runtime",
    }


def validate_runtime(metadata, guard):
    from importlib.metadata import version

    expected = {
        "reference_sha256": REFERENCE_SHA256,
        "scene_sha256": SCENE_SHA256,
        "solver": guard.identity,
        "physics_dt": 0.005,
        "decimation": 4,
        "ls_iterations": 20,
    }
    for key, value in expected.items():
        if metadata["identity"].get(key) != value:
            raise ValueError("Policy runtime differs: " + key)
    for name, expected_version in metadata["identity"]["dependencies"].items():
        if version(name) != expected_version:
            raise ValueError(f"Policy dependency differs: {name}, expected {expected_version}")
