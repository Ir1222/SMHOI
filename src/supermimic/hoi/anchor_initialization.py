"""Explicit old-HOI -> anchor weight transfer; never relax full-resume checks."""

from dataclasses import asdict

import torch

from supermimic.hoi.policy_features import feature_schema, config_feature_schema
from supermimic.hoi.reference import sha256
from supermimic.hoi.training_checkpoint import SCHEMA, cpu_tree, validate_tensors
from supermimic.hoi.training_safety import finite


def expand_policy_weights(actor, critic, source_actor, source_critic):
    """Preserve the old function for ANY anchor by zeroing only new columns.

    Returns validated states without changing either module. Fixed normalization
    buffers must match; a changed scale cannot be imported as a learned weight.
    """
    if not actor.anchor_obs or not critic.anchor_obs:
        raise ValueError("Weight expansion requires anchor Actor and Critic")
    expanded = []
    for module, source, first, scale, split in (
        (actor, source_actor, "decoder.net.0.weight", None, 1058),
        (critic, source_critic, "mlp.net.0.weight", "robot_goal_scale", 148 + 680),
    ):
        target = cpu_tree(module.state_dict())
        if source.keys() != target.keys():
            raise ValueError("Unexpected source policy state keys")
        buffers = dict(module.named_buffers())
        result = {}
        for key, expected in target.items():
            old = source[key]
            shape = list(expected.shape)
            if key == first:
                shape[1] -= 9 + int(getattr(module, "remaining_time", False))
            elif key == scale:
                shape[0] -= 9
            if not isinstance(old, torch.Tensor) or list(old.shape) != shape or old.dtype != expected.dtype:
                raise ValueError(f"Incompatible legacy tensor {key}")
            if key in buffers:
                legacy_buffer = expected[:-9] if key == scale else expected
                if not torch.equal(old.cpu(), legacy_buffer):
                    raise ValueError(f"Changed fixed policy buffer {key}")
                result[key] = expected
            elif key == first:
                new = torch.zeros_like(expected)
                new[:, :split] = old[:, :split]
                end = expected.shape[1] - int(getattr(module, "remaining_time", False))
                new[:, split + 9:end] = old[:, split:]
                result[key] = new
            else:
                result[key] = old
        finite("anchor initialization", result)
        expanded.append(result)
    return tuple(expanded)


def initialize_anchor(trainer, path):
    """Load weights before optimizers/Replay exist; new startup remains mandatory."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    from supermimic.hoi.critic_time import value_parameterization_change
    value_change=value_parameterization_change(saved,trainer.cfg)
    if (saved.get("schema") != SCHEMA or saved.get("features") != feature_schema(False)
            or saved.get("artifact_kind") != "training state"
            or saved.get("optimizer_steps", {}).get("actor", 0) <= 0):
        raise ValueError("Expected a trained legacy HOI checkpoint for anchor initialization")
    expected_identity = trainer.identity
    source_identity = saved.get("identity", {})
    # New code and policy schema are the explicit purpose of this transfer.
    # World count may differ; all physical/reference/dependency identities remain strict.
    for key in expected_identity.keys() - {"code_sha256", "policy_schema", "native_model"}:
        if source_identity.get(key) != expected_identity[key]:
            raise ValueError(f"Changed initialization identity: {key}")
    for key in ("compiled_arrays_sha256", "options"):
        if source_identity.get("native_model", {}).get(key) != expected_identity["native_model"][key]:
            raise ValueError(f"Changed native initialization model: {key}")
    current_config = cpu_tree(asdict(trainer.cfg))
    for key in ("world_model", "reward"):
        if saved["config"].get(key) != current_config[key]:
            raise ValueError(f"Changed initialization configuration: {key}")
    source_models = saved["models"]
    target_wm = trainer.wm.state_dict()
    validate_tensors(source_models["wm"], target_wm, where="initialization/wm")
    finite("initialization WM", source_models["wm"])
    for name, value in trainer.wm.named_buffers():
        if not torch.equal(value.cpu(), source_models["wm"][name]):
            raise ValueError(f"Changed WM fixed buffer {name}")
    actor, critic = expand_policy_weights(
        trainer.policy, trainer.critic, source_models["policy"], source_models["critic"]
    )
    trainer.wm.load_state_dict(source_models["wm"], strict=True)
    trainer.policy.load_state_dict(actor, strict=True)
    trainer.critic.load_state_dict(critic, strict=True)
    return {
        "kind": "weights-only anchor initialization",
        "source": str(path.resolve()), "source_sha256": sha256(path),
        "source_iteration": saved["counters"]["iteration"],
        "source_optimizer_steps": saved["optimizer_steps"],
        "source_code_sha256": source_identity["code_sha256"],
        "target_code_sha256": expected_identity["code_sha256"],
        "source_features": saved["features"],
        "target_features": config_feature_schema(trainer.cfg),
        "new_anchor_columns": "zero; old Actor and raw Critic function preserved before training",
        "value_parameterization_change":value_change,
        "restored": ["wm_weights", "actor_weights", "critic_weights"],
        "fresh": ["optimizers", "replay", "sampler", "rng", "schedule", "startup"],
    }


def initialize_same_anchor(trainer, path):
    """Checked equal-layout transfer; explicitly fresh training state and schedule."""
    saved = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    from supermimic.hoi.critic_time import source_time_flag, introducing_time, expand_time_weights
    add_time=introducing_time(saved,trainer.cfg)
    from supermimic.hoi.critic_time import value_parameterization_change
    value_change=value_parameterization_change(saved,trainer.cfg)
    if (saved.get('schema') != SCHEMA or saved.get('features') != feature_schema(True,source_time_flag(saved))
            or saved.get('artifact_kind') != 'training state'
            or saved.get('optimizer_steps', {}).get('actor', 0) <= 0):
        raise ValueError('Expected a trained anchor HOI checkpoint')
    source_identity = saved.get('identity', {})
    if source_identity.get('policy_schema') != saved['features']:
        raise ValueError('Source feature identity differs from its schema')
    excluded={'code_sha256','native_model'} | ({'policy_schema'} if add_time else set())
    for key in trainer.identity.keys() - excluded:
        if source_identity.get(key) != trainer.identity[key]:
            raise ValueError(f'Changed same-anchor initialization identity: {key}')
    for key in ('compiled_arrays_sha256', 'options'):
        if source_identity.get('native_model', {}).get(key) != trainer.identity['native_model'][key]:
            raise ValueError(f'Changed native initialization model: {key}')
    current_config = cpu_tree(asdict(trainer.cfg))
    for key in ('world_model', 'reward'):
        if saved['config'].get(key) != current_config[key]:
            raise ValueError(f'Changed initialization configuration: {key}')
    source_models=dict(saved['models'])
    if add_time:
        source_models['critic']=expand_time_weights(source_models['critic'],trainer.critic.state_dict())
    for name in ('wm', 'policy', 'critic'):
        module = getattr(trainer, name)
        state = source_models[name]
        validate_tensors(state, module.state_dict(), where='anchor-transfer/' + name)
        finite('anchor-transfer/' + name, state)
        for key, buffer in module.named_buffers():
            if not torch.equal(state[key].cpu(), buffer.cpu()):
                raise ValueError(f'Changed fixed {name} buffer: {key}')
    for name in ('wm', 'policy', 'critic'):
        getattr(trainer, name).load_state_dict(source_models[name], strict=True)
    return {
        'kind': 'same-anchor weights-only initialization',
        'source': str(path.resolve()), 'source_sha256': sha256(path),
        'source_iteration': saved['counters']['iteration'],
        'source_optimizer_steps': saved['optimizer_steps'],
        'source_code_sha256': source_identity['code_sha256'],
        'target_code_sha256': trainer.identity['code_sha256'],
        'source_features': saved['features'], 'target_features': config_feature_schema(trainer.cfg),
        'new_remaining_time_column': 'zero' if add_time else None,
        'value_parameterization_change':value_change,
        'restored': ['wm_weights', 'actor_weights', 'critic_weights'],
        'fresh': ['optimizers', 'replay', 'sampler', 'rng', 'schedule', 'startup'],
    }
