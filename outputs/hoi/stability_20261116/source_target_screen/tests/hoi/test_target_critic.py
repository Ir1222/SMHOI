"""Slow targets advance once per transaction and preserve Actor input gradients."""

import copy
from types import SimpleNamespace

import pytest
import torch

from p7_policy_fixtures import fixture,start_batch
from supermimic.hoi.stability_config import StabilityCfg
from supermimic.hoi.stability import stable_update
from supermimic.hoi.target_critic import install_target_critic,bootstrap_network
from supermimic.hoi.training_config import HOITrainConfig


def setup_target(tmp_path):
    fx=fixture(anchor=True,horizon=2); cfg=HOITrainConfig()
    cfg.stability=StabilityCfg(enabled=True,target_critic_tau=.005)
    owner=SimpleNamespace(cfg=cfg,critic=fx.critic,policy_trainer=fx.trainer,device='cpu',
        learning_safety=SimpleNamespace(steps={'actor':0,'critic':0,'wm':0}),
        log_dir=tmp_path,num_updates=0,iteration=0,identity={})
    fx.trainer.stability=cfg.stability; fx.trainer.stability_owner=owner
    install_target_critic(owner)
    starts=start_batch(fx,(350,430,650,838))
    return fx,owner,SimpleNamespace(sample_starts=lambda *args:starts)


def test_target_only_td_keeps_actor_objective_and_online_network(tmp_path):
    fx,owner,buffer=setup_target(tmp_path); start=buffer.sample_starts()
    # Change only the target output bias.
    with torch.no_grad():
        owner.target_critic.mlp.net[-1].bias.add_(3.)
    _,j0,ro,inputs,xi=fx.trainer.actor_loss(start)
    target_y=fx.trainer.critic_batch(ro,xi,inputs)[1]
    target=fx.trainer.target_critic; del fx.trainer.target_critic
    _,j1,_,_,_=fx.trainer.actor_loss(start)
    online_y=fx.trainer.critic_batch(ro,xi,inputs)[1]
    assert torch.equal(j0,j1)
    assert not torch.equal(target_y,online_y)
    fx.trainer.target_critic=target
    owner.cfg.stability.actor_use_target_critic=True
    _,j2,_,_,_=fx.trainer.actor_loss(start)
    assert j2>j1
    assert fx.trainer.critic is fx.critic


def test_actor_target_retains_input_gradient_without_target_parameter_gradient():
    online=torch.nn.Linear(1,1,bias=False)
    target=torch.nn.Linear(1,1,bias=False).requires_grad_(False)
    with torch.no_grad():target.weight.fill_(2.)
    trainer=SimpleNamespace(critic=online,target_critic=target,
        stability=StabilityCfg(enabled=True,target_critic_tau=.005,actor_use_target_critic=True))
    x=torch.ones(1,1,requires_grad=True)
    with bootstrap_network(trainer,actor=True):
        value=trainer.critic(x)
    value.sum().backward()
    assert x.grad.item()==2 and target.weight.grad is None
    assert trainer.critic is online


def test_target_advances_once_after_all_critic_minibatches(tmp_path):
    fx,owner,buffer=setup_target(tmp_path)
    before=copy.deepcopy(owner.target_critic.state_dict())
    stable_update(fx.trainer,buffer)
    assert int(owner.target_critic_steps)==1
    assert fx.trainer.cfg.critic_epochs*fx.trainer.cfg.critic_minibatches>1
    for key,value in owner.target_critic.named_parameters():
        expected=before[key].lerp(fx.critic.state_dict()[key],.005)
        torch.testing.assert_close(value,expected,rtol=0,atol=0)


def test_failed_target_commit_rolls_back_target_actor_critic_and_adams(tmp_path,monkeypatch):
    from supermimic.hoi import target_critic
    fx,owner,buffer=setup_target(tmp_path)
    stable_update(fx.trainer,buffer)
    models=(fx.policy,fx.critic,owner.target_critic)
    before=[copy.deepcopy(m.state_dict()) for m in models]
    optimizers=(fx.trainer.opt,fx.trainer.critic_opt)
    adam_before=[copy.deepcopy(o.state_dict()) for o in optimizers]
    original=target_critic.advance_target
    def fail(owner):
        original(owner)
        raise FloatingPointError('injected EMA failure')
    monkeypatch.setattr(target_critic,'advance_target',fail)
    with pytest.raises(FloatingPointError,match='injected EMA'):
        stable_update(fx.trainer,buffer)
    from test_training_stability import tree_equal
    for old,current in zip(before,models):tree_equal(old,current.state_dict())
    for old,current in zip(adam_before,optimizers):tree_equal(old,current.state_dict())
    assert int(owner.target_critic_steps)==1


def test_actor_target_cannot_be_selected_without_target_state():
    with pytest.raises(ValueError,match='requires a target'):
        StabilityCfg(enabled=True,actor_use_target_critic=True).validate()
