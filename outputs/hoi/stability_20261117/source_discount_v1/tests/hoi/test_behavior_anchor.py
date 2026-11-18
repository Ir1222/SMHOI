"""Frozen real-state anchoring isolates gradients and survives checkpoint forks."""
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from p7_policy_fixtures import fixture,start_batch
from supermimic.hoi.behavior_anchor import (
    BehaviorAnchorCfg,behavior_anchor_loss,fork_behavior_teacher,validate_frozen_teacher,
)
from supermimic.hoi.stability import stable_update
from supermimic.hoi.stability_config import StabilityCfg
from test_training_stability import tree_equal


def setup():
    fx=fixture(anchor=True,horizon=2)
    teacher=deepcopy(fx.policy).eval().requires_grad_(False)
    with torch.no_grad():teacher.decoder.net[-1].bias.add_(.3)
    fx.trainer.behavior_teacher=teacher
    fx.trainer.behavior_anchor_weight=.001
    fx.trainer.stability=StabilityCfg(enabled=True,critic_survival_weight=True,critic_loss='huber')
    starts=start_batch(fx,(350,430,650,838))
    return fx,teacher,starts


def test_auxiliary_gradient_only_reaches_actor_and_consumes_no_rng():
    fx,teacher,start=setup()
    start.hist_states.requires_grad_(True);start.hist_actions.requires_grad_(True)
    start.state.requires_grad_(True)
    rng=torch.get_rng_state().clone()
    loss=behavior_anchor_loss(fx.trainer,start)
    assert loss.item()==pytest.approx(.09)
    loss.backward()
    assert torch.equal(torch.get_rng_state(),rng)
    assert fx.policy.decoder.net[-1].bias.grad.abs().sum()>0
    assert all(p.grad is None for p in teacher.parameters())
    assert all(p.grad is None for p in fx.wm.parameters())
    assert start.state.grad is None and start.hist_states.grad is None and start.hist_actions.grad is None


def test_anchor_changes_only_loss_not_rollout_or_original_return():
    fx,teacher,start=setup()
    result=fx.trainer.actor_loss(start)
    del fx.trainer.behavior_teacher
    original=fx.trainer.actor_loss(start)
    torch.testing.assert_close(result[0]-original[0],torch.tensor(.00009,dtype=result[0].dtype))
    assert torch.equal(result[1],original[1]) and torch.equal(result[2].states,original[2].states)
    assert behavior_anchor_loss(fx.trainer,start) is None


def test_teacher_remains_frozen_through_success_and_failed_transaction(monkeypatch):
    fx,teacher,start=setup();before=deepcopy(teacher.state_dict())
    buffer=SimpleNamespace(sample_starts=lambda *args:start)
    metrics=stable_update(fx.trainer,buffer)
    assert metrics['behavior_anchor/weight']==.001
    tree_equal(before,teacher.state_dict())
    actor_before=deepcopy(fx.policy.state_dict());adam_before=deepcopy(fx.trainer.opt.state_dict())
    def fail(*args,**kwargs):raise FloatingPointError('injected anchor transaction failure')
    monkeypatch.setattr(fx.trainer.critic_opt,'step',fail)
    with pytest.raises(FloatingPointError,match='injected anchor'):
        stable_update(fx.trainer,buffer)
    tree_equal(before,teacher.state_dict());tree_equal(actor_before,fx.policy.state_dict())
    tree_equal(adam_before,fx.trainer.opt.state_dict())


def test_fork_adds_teacher_without_replacing_student_and_rejects_rebinding():
    actor=torch.nn.Linear(2,1);teacher=deepcopy(actor).requires_grad_(False)
    owner=SimpleNamespace(behavior_teacher=teacher,cfg=SimpleNamespace(behavior_anchor=BehaviorAnchorCfg(.001,'teacher.pt','a'*64)))
    models={'policy':deepcopy(actor.state_dict())};old=deepcopy(models['policy'])
    assert fork_behavior_teacher(models,{},owner)
    tree_equal(old,models['policy']);validate_frozen_teacher(owner,models)
    with pytest.raises(ValueError,match='silently replace'):
        fork_behavior_teacher(models,{'behavior_anchor':{'teacher_sha256':'b'*64}},owner)
    models['behavior_teacher']['bias'].add_(1.)
    with pytest.raises(ValueError,match='Saved frozen teacher differs'):
        validate_frozen_teacher(owner,models)


@pytest.mark.parametrize('cfg',[BehaviorAnchorCfg(-1),BehaviorAnchorCfg(float('nan')),BehaviorAnchorCfg(.001),BehaviorAnchorCfg(.001,'x','bad')])
def test_invalid_teacher_configuration_fails_closed(cfg):
    with pytest.raises(ValueError):cfg.validate()
