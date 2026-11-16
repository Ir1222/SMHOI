"""Regression tests for poisoned imagined tails and transactional learning."""

import copy
from types import SimpleNamespace

import pytest
import torch

from p7_policy_fixtures import fixture, start_batch
from supermimic.hoi.stability import critic_weights, stable_update, weighted_critic_loss
from supermimic.hoi.stability_config import StabilityCfg


def tree_equal(a, b):
    if isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            tree_equal(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            tree_equal(x, y)
    else:
        assert a == b


def test_zero_weight_nonfinite_padding_is_excluded_before_arithmetic():
    prediction = torch.tensor([2., float('nan')], requires_grad=True)
    loss = weighted_critic_loss(prediction, torch.tensor([1., float('inf')]),
                                torch.tensor([1., 0.]), 'huber', 1.)
    assert loss == .5
    loss.backward()
    torch.testing.assert_close(prediction.grad, torch.tensor([1., 0.]))
    assert weighted_critic_loss(prediction, prediction, torch.zeros(2), 'mse', 1.) is None


def test_survival_matches_valid_pretransition_rows_and_is_detached():
    ro = SimpleNamespace(survival=torch.tensor([[1., 1.], [.5, .01], [.25, .001]], requires_grad=True),
                         rewards=torch.zeros(2, 2), valid=torch.tensor([[True, True], [True, False]]))
    weight = critic_weights(ro, survival_weight=True)
    torch.testing.assert_close(weight, torch.tensor([1., 1., .5]))
    assert not weight.requires_grad
    ro.survival = torch.zeros_like(ro.survival)
    with pytest.raises(ValueError, match='nonempty'):
        critic_weights(ro, survival_weight=True)


def test_low_survival_extreme_tail_does_not_dominate_robust_gradient():
    p = torch.zeros(2, requires_grad=True)
    target = torch.tensor([1., -1e8])
    loss = weighted_critic_loss(p, target, torch.tensor([1., 1e-8]), 'huber', 1.)
    loss.backward()
    assert p.grad[0] == pytest.approx(-1.)
    assert 0 < p.grad[1] < 2e-8
    # A genuine likely failure retains a learning signal.
    p2 = torch.zeros(1, requires_grad=True)
    weighted_critic_loss(p2, torch.tensor([-100.]), torch.ones(1), 'huber', 1.).backward()
    assert p2.grad.item() == 1.


def test_unweighted_mse_update_preserves_original_parameters_and_adam():
    torch.set_num_threads(1)
    torch.manual_seed(14)
    old = fixture(anchor=True, horizon=2)
    torch.manual_seed(14)
    new = fixture(anchor=True, horizon=2)
    new.trainer.stability = StabilityCfg(enabled=True)
    st_old, st_new = start_batch(old, (350, 430, 650, 838)), start_batch(new, (350, 430, 650, 838))
    torch.manual_seed(71)
    original = old.trainer.update(SimpleNamespace(sample_starts=lambda *a: st_old))
    torch.manual_seed(71)
    measured = new.trainer.update(SimpleNamespace(sample_starts=lambda *a: st_new))
    # Actor commits after Critic, using the same pre-update gradient.
    for a, b in ((old.policy, new.policy), (old.critic, new.critic)):
        tree_equal(a.state_dict(), b.state_dict())
    tree_equal(old.trainer.opt.state_dict(), new.trainer.opt.state_dict())
    tree_equal(old.trainer.critic_opt.state_dict(), new.trainer.critic_opt.state_dict())
    assert measured['imag_objective'] == original['imag_objective']
    assert measured['critic_loss_last'] == original['critic_loss']
    assert measured['critic_loss_max'] >= measured['critic_loss']


def test_nonfinite_targets_are_rejected_before_any_actor_update():
    fx = fixture(anchor=True, horizon=2)
    fx.trainer.stability = StabilityCfg(enabled=True)
    st = start_batch(fx, (350, 430, 650, 838))
    before = copy.deepcopy(fx.policy.state_dict())
    original = fx.trainer.critic_batch
    def poisoned(*args, **kwargs):
        x, y, values, targets = original(*args, **kwargs)
        y = y.clone(); y[0] = float('nan')
        return x, y, values, targets
    fx.trainer.critic_batch = poisoned
    with pytest.raises(FloatingPointError, match='Pre-update Critic'):
        stable_update(fx.trainer, SimpleNamespace(sample_starts=lambda *a: st))
    tree_equal(before, fx.policy.state_dict())
    assert not fx.trainer.opt.state and not fx.trainer.critic_opt.state


def test_partial_critic_steps_restore_parameters_and_adam():
    fx = fixture(anchor=True, horizon=2)
    fx.trainer.stability = StabilityCfg(enabled=True, critic_survival_weight=True, critic_loss='huber')
    st = start_batch(fx, (350, 430, 650, 838))
    buffer = SimpleNamespace(sample_starts=lambda *a: st)
    stable_update(fx.trainer, buffer)  # Nonempty Adam moments must also be restored.
    before = [copy.deepcopy(x.state_dict()) for x in (fx.policy, fx.critic, fx.trainer.opt, fx.trainer.critic_opt)]
    original = fx.trainer.critic_opt.step
    count = 0
    def fail_after_second_step(*args, **kwargs):
        nonlocal count
        result = original(*args, **kwargs); count += 1
        if count == 2:
            raise FloatingPointError('injected partial-update failure')
        return result
    fx.trainer.critic_opt.step = fail_after_second_step
    with pytest.raises(FloatingPointError, match='injected'):
        stable_update(fx.trainer, buffer)
    assert count == 2
    for state, current in zip(before, (fx.policy, fx.critic, fx.trainer.opt, fx.trainer.critic_opt)):
        tree_equal(state, current.state_dict())


def test_configuration_cannot_silently_enable_algorithm_without_dispatch():
    with pytest.raises(ValueError, match='require stability.enabled'):
        StabilityCfg(critic_survival_weight=True).validate()
    with pytest.raises(ValueError, match='positive'):
        StabilityCfg(enabled=True, huber_delta=0).validate()


def test_segment_boundary_is_operational_but_learning_config_remains_strict():
    from supermimic.hoi.training_config import HOITrainConfig
    from supermimic.hoi.training_checkpoint import config_contract
    a, b = HOITrainConfig(), HOITrainConfig()
    a.stability.stop_after_actor_updates = 500
    b.stability.stop_after_actor_updates = 3000
    assert config_contract(a) == config_contract(b)
    b.stability.enabled = True
    assert config_contract(a) != config_contract(b)


def test_anomaly_snapshot_contains_replayable_weights_rng_and_reward_terms(tmp_path):
    from supermimic.hoi.training_config import HOITrainConfig
    fx = fixture(anchor=True, horizon=2)
    fx.trainer.stability = StabilityCfg(enabled=True, target_alert_abs=1e-9, max_alert_snapshots=1)
    fx.trainer.stability_owner = SimpleNamespace(
        log_dir=tmp_path, num_updates=7, iteration=35, cfg=HOITrainConfig(), identity={},
        learning_safety=SimpleNamespace(steps={'wm': 0, 'actor': 0, 'critic': 0}))
    st = start_batch(fx, (350, 430, 650, 838))
    stable_update(fx.trainer, SimpleNamespace(sample_starts=lambda *a: st))
    saved = torch.load(next((tmp_path/'anomalies').glob('*.pt')), weights_only=True)
    assert saved['before_update']['policy'].keys() == fx.policy.state_dict().keys()
    assert saved['rng_before_sampling']['torch'].dtype == torch.uint8
    assert saved['rollout_diagnostics']['terms'].shape[:2] == (2, 4)
    assert saved['start']['local_frame'].tolist() == [350, 430, 650, 838]
