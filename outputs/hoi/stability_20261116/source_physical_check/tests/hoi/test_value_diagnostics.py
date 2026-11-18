"""Diagnostic tails exclude padding and leave the original TD batch untouched."""

from types import SimpleNamespace

import torch

from supermimic.hoi.imagination import HOIPolicyTrainer
from supermimic.imagination.policy_trainer import PolicyTrainer


def test_value_diagnostics_preserve_targets_and_exclude_padding(monkeypatch):
    trainer = object.__new__(HOIPolicyTrainer)
    values = torch.tensor([[2., -3.], [4., 5.], [6., -1e9]])
    targets = torch.tensor([-12., 8., 1.])
    original = ((torch.ones(3, 2),), targets, values, targets.view(3, 1))
    monkeypatch.setattr(PolicyTrainer, "critic_batch", lambda *args: original)
    result = trainer.critic_batch(SimpleNamespace(lengths=torch.tensor([2, 1])), None)
    assert result is original
    assert trainer.value_diagnostics == {
        "critic_value_min": -3., "critic_value_max": 6.,
        "critic_target_min": -12., "critic_target_max": 8.,
    }
    assert values[-1, -1] == -1e9 and torch.equal(targets, torch.tensor([-12., 8., 1.]))
    trainer.critic_batch(SimpleNamespace(lengths=None), None)
    assert trainer.value_diagnostics["critic_value_min"] == -1e9
