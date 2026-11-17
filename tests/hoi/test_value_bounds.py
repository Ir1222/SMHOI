from types import SimpleNamespace

import pytest
import torch

from p7_policy_fixtures import fixture, start_batch
from supermimic.hoi.stability_config import StabilityCfg
from supermimic.hoi.value_bounds import discounted_upper_bound, project, rollout_bounds
from supermimic.imagination.policy_trainer import frozen_parameters


def test_bound_matches_maximum_rewards_and_zero_natural_terminal():
    remaining = torch.tensor([0, 1, 2, 100])
    for gamma in (0., .99, 1.):
        expected = torch.tensor([sum(.18 * gamma ** t for t in range(int(n))) for n in remaining], dtype=torch.float64)
        actual = discounted_upper_bound(remaining, .18, gamma, dtype=torch.float64)
        torch.testing.assert_close(actual, expected, rtol=1e-14, atol=1e-14)


def test_only_impossible_positive_value_gradient_is_removed():
    owner = SimpleNamespace()
    raw = torch.tensor([-100., .05, 10.], requires_grad=True)
    upper = torch.tensor([.18, .18, .18])
    bounded = project(owner, raw, upper, torch.ones(3, dtype=torch.bool), 'actor')
    torch.testing.assert_close(bounded, torch.tensor([-100., .05, .18]))
    bounded.sum().backward()
    torch.testing.assert_close(raw.grad, torch.tensor([1., 1., 0.]))
    assert raw.detach()[-1] == 10  # The raw diagnostic is not overwritten.


def test_masked_td_uses_known_remaining_horizon_and_retains_raw_values():
    torch.set_num_threads(1)
    fx = fixture(anchor=True, horizon=3)
    fx.trainer.stability = StabilityCfg(enabled=True, finite_horizon_value_bound=True)
    with torch.no_grad():
        for parameter in fx.critic.parameters():
            parameter.zero_()
        fx.critic.mlp.net[-1].bias.fill_(100.)
    start = start_batch(fx, (0, 620, 830, 838))
    with frozen_parameters(fx.wm, fx.critic):
        loss, score, ro, inputs, xi = fx.trainer.actor_loss(start)
        x, target, raw, shaped = fx.trainer.critic_batch(ro, xi, inputs)
    upper = rollout_bounds(fx.trainer, ro)
    assert bool((shaped[ro.valid] <= upper[:-1][ro.valid] + 1e-12).all())
    assert raw.max() == 100
    assert fx.trainer.value_bound_metrics['value_bound/actor_fraction'] == 1
    # Frame838 has one outgoing transition and no value beyond natural frame839.
    torch.testing.assert_close(shaped[0, -1], ro.rewards[0, -1])
    assert upper[1, -1] == 0
    assert len(target) == int(ro.valid.sum())


def test_bound_requires_declared_stability_experiment():
    with pytest.raises(ValueError, match='stability.enabled'):
        StabilityCfg(finite_horizon_value_bound=True).validate()
