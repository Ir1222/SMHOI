"""Opt-in weak action anchoring on real Replay starts, with a frozen teacher."""
from copy import deepcopy
from dataclasses import dataclass
import math
from pathlib import Path
import re

import torch

from supermimic.hoi.policy_features import policy_goal
from supermimic.hoi.reference import sha256
from supermimic.hoi.training_safety import finite


@dataclass
class BehaviorAnchorCfg:
    weight: float = 0.0
    teacher_checkpoint: str | None = None
    teacher_sha256: str | None = None

    def validate(self):
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError('Behavior anchor weight must be finite and nonnegative')
        if self.weight:
            if not self.teacher_checkpoint or not re.fullmatch('[0-9a-f]{64}', self.teacher_sha256 or ''):
                raise ValueError('Enabled behavior anchor requires a SHA-bound teacher checkpoint')


def install_behavior_teacher(owner):
    cfg = owner.cfg.behavior_anchor
    if not cfg.weight:
        return
    path = Path(cfg.teacher_checkpoint)
    if sha256(path) != cfg.teacher_sha256:
        raise ValueError('Behavior teacher file SHA differs')
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved.get('artifact_kind') not in ('training state', 'evaluation weights') or saved['optimizer_steps']['actor'] < 1:
        raise ValueError('Behavior teacher must be a trained checkpoint')
    # Different learning code is explicit; physical/reference/feature contracts
    # remain identical. Native world count is irrelevant to the frozen Actor.
    for key in owner.identity.keys() - {'code_sha256', 'native_model'}:
        if saved['identity'].get(key) != owner.identity[key]:
            raise ValueError('Behavior teacher identity differs: '+key)
    teacher = deepcopy(owner.policy).eval().requires_grad_(False)
    teacher.load_state_dict(saved['models']['policy'], strict=True)
    for name, value in owner.policy.named_buffers():
        if not torch.equal(value.cpu(), saved['models']['policy'][name]):
            raise ValueError('Behavior teacher fixed feature scale differs: '+name)
    owner.behavior_teacher = teacher
    owner.policy_trainer.behavior_teacher = teacher
    owner.policy_trainer.behavior_anchor_weight = cfg.weight


def behavior_anchor_loss(trainer, start):
    """Noise-free same-input action MSE at real starts; no imagined-state cloning.

    Detached history/state/context isolates this auxiliary gradient to the Actor.
    It does not resample Replay or RNG and never changes the physical reward.
    """
    teacher = getattr(trainer, 'behavior_teacher', None)
    if teacher is None:
        return None
    with torch.no_grad():
        adapter = trainer.observation_adapter
        hist = torch.stack([adapter.observation(s, a, start.xi)
                            for s, a in zip(start.hist_states, start.hist_actions, strict=True)])
        observation = adapter.flatten_history(hist)
        goal = policy_goal(trainer.registry, start.clip_id, start.local_frame, start.state, trainer.wm,
                           anchor_obs=trainer.cfg.anchor_obs, obs_noise=False)
        target = teacher(observation, goal)
    action = trainer.policy(observation, goal)
    finite('Real-start behavior anchor actions', action, target)
    mse = (action-target).square().mean()
    return mse


def fork_behavior_teacher(models, source_config, owner):
    """Add explicit frozen auxiliary weights without replacing inherited Actor."""
    if 'behavior_teacher' in models:
        if not hasattr(owner, 'behavior_teacher'):
            raise ValueError('Removing an existing behavior teacher requires a separate migration')
        previous = source_config.get('behavior_anchor', {})
        if previous.get('teacher_sha256') != owner.cfg.behavior_anchor.teacher_sha256:
            raise ValueError('Cannot silently replace an inherited frozen teacher')
        return False
    if hasattr(owner, 'behavior_teacher'):
        models['behavior_teacher'] = {k:v.detach().cpu().clone() for k,v in owner.behavior_teacher.state_dict().items()}
        return True
    return False


def validate_frozen_teacher(owner, models):
    if not hasattr(owner, 'behavior_teacher'):
        return
    for key, value in owner.behavior_teacher.state_dict().items():
        if not torch.equal(value.cpu(), models['behavior_teacher'][key]):
            raise ValueError('Saved frozen teacher differs from its SHA-bound source: '+key)
