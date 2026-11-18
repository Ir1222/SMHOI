"""Finite-horizon value units, gradients and migration contract."""
from types import SimpleNamespace

import pytest
import torch

from p7_policy_fixtures import fixture, start_batch
from supermimic.hoi.critic_time import expand_time_weights, value_parameterization_change
from supermimic.hoi.imagination import HOIPolicyTrainer
from supermimic.hoi.physical_critic import PhysicalCriticCfg, PhysicalValueCache, physical_auxiliary_loss
from supermimic.hoi.policy import HOICritic
from supermimic.hoi.policy_features import with_remaining_time, critic_features
from supermimic.hoi.stability_config import StabilityCfg
from supermimic.hoi.target_critic import install_target_critic, advance_target
from supermimic.hoi.training_checkpoint import config_contract, restore, research_authority, SCHEMA
from supermimic.hoi.policy_features import config_feature_schema
from supermimic.hoi.training_config import HOITrainConfig


def critic(scaled=True):
    return HOICritic(True, True, **({'value_scale_gamma':.99, 'reference_transitions':839} if scaled else {})).double()


def inputs(frames):
    frames=torch.tensor(frames)
    xs=[torch.randn(len(frames),w,dtype=torch.float64) for w in (148,839,33,4)]
    xs[0]=with_remaining_time(xs[0],frames,torch.full_like(frames,840))
    return xs


def constant(model,value):
    with torch.no_grad():
        for p in model.parameters(): p.zero_()
        model.mlp.net[-1].bias.fill_(value)


def test_disabled_path_and_enabled_construction_preserve_weights_and_rng():
    torch.manual_seed(59); original=HOICritic(True,True).double(); rng=torch.get_rng_state()
    torch.manual_seed(59); off=critic(False)
    assert torch.equal(rng,torch.get_rng_state())
    x=inputs([0,789,838,839])
    assert torch.equal(original(*x),off(*x))
    torch.manual_seed(59); on=critic()
    assert torch.equal(rng,torch.get_rng_state())
    assert on.state_dict().keys()==original.state_dict().keys()
    for name,value in original.state_dict().items(): assert torch.equal(value,on.state_dict()[name])
    assert 'value_parameterization' not in off.metadata()
    assert on.metadata()['value_parameterization']['raw_output']=='unconstrained'


@pytest.mark.parametrize('reward',[.14,-.14])
def test_constant_reward_matches_finite_geometric_sum_and_terminal(reward):
    model=critic(); constant(model,reward/(1-.99))
    frames=[0,789,820,838,839]
    actual=model(*inputs(frames))
    expected=torch.tensor([sum(reward*.99**i for i in range(839-f)) for f in frames],dtype=torch.float64)
    torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
    assert actual[-1].item()==0
    actual[-1].backward()
    assert all(not p.grad.any() for p in model.parameters())


def test_physical_input_jacobians_scale_and_time_derivative_has_product_term():
    raw=critic(False); scaled=critic(); scaled.load_state_dict(raw.state_dict())
    x=[v.requires_grad_() for v in inputs([0,789,838,839])]
    raw_value=raw(*x); value=scaled(*x)
    a=torch.autograd.grad(raw_value.sum(),x,retain_graph=True)
    b=torch.autograd.grad(value.sum(),x)
    factor=-torch.expm1(x[0][:,-1]*scaled.value_scale_log_discount)
    for i in range(4):
        expected=a[i]*factor[:,None]
        if i==0:
            expected=expected.clone()
            expected[:,-1]+=raw_value*(-scaled.value_scale_log_discount)*torch.exp(x[0][:,-1]*scaled.value_scale_log_discount)
        torch.testing.assert_close(b[i],expected,rtol=1e-11,atol=1e-12)
    assert all(not g[-1].any() for g in b[1:])
    assert not b[0][-1,:148].any()


def test_imagined_time_and_value_match_physical_inputs_including_terminal():
    fx=fixture(anchor=True,horizon=3); model=critic()
    model.load_state_dict(expand_time_weights(fx.critic.state_dict(),model.state_dict()))
    fx.critic=model; fx.trainer=HOIPolicyTrainer(fx.wm,fx.policy,model,fx.registry,fx.reward,fx.trainer.cfg)
    start=start_batch(fx,(789,838)); loss,_,ro,built,xi=fx.trainer.actor_loss(start)
    for t in range(len(ro.states)):
        live=t<=ro.lengths
        if not live.any(): continue
        frames=ro.context.local_frames[t,live]; clip=start.clip_id[live]; ref=fx.registry.gather(clip,frames)
        physical=with_remaining_time(critic_features(ro.states[t,live],ro.previous_actions[t,live],ref,fx.wm.spec,fx.wm.support),frames,fx.registry.lengths(clip))
        torch.testing.assert_close(physical,built[0][t,live],rtol=1e-12,atol=1e-12)
        args=(built[1][t,live],xi[live],built[2][t,live])
        torch.testing.assert_close(model(physical,*args),model(built[0][t,live],*args))
    assert model(built[0][1,1:2],built[1][1,1:2],xi[1:2],built[2][1,1:2]).item()==0
    loss.backward(); assert fx.policy.decoder.net[0].weight.grad.norm()>0
    X,Y,_,_=fx.trainer.critic_batch(ro,xi,built)
    assert torch.isfinite(model(*X)).all() and torch.isfinite(Y).all()


def test_mc_supervision_and_ema_use_scaled_values_in_original_reward_units():
    model=critic(); constant(model,14.)
    cfg=HOITrainConfig(); cfg.stability=StabilityCfg(enabled=True,critic_remaining_time=True,critic_horizon_scale=True,target_critic_tau=.005,critic_loss='huber')
    cache=PhysicalValueCache(PhysicalCriticCfg(),839,'cpu',dtype=torch.float64,feature_width=149)
    xs=inputs([838]); cache.count.fill_(1); cache.actor_update.fill_(1); cache.targets[0]=.14
    for key,x in zip(('features','goals','xi','root'),xs): getattr(cache,key)[:1].copy_(x)
    owner=SimpleNamespace(cfg=cfg,critic=model,device='cpu',physical_value_cache=cache,learning_safety=SimpleNamespace(steps={'actor':1}))
    trainer=SimpleNamespace(critic=model,stability_owner=owner,stability=cfg.stability);owner.policy_trainer=trainer
    assert physical_auxiliary_loss(trainer).item()<1e-25
    install_target_critic(owner)
    with torch.no_grad(): model.mlp.net[-1].bias.fill_(24.)
    advance_target(owner)
    assert owner.target_critic(*xs).item()==pytest.approx(.1405)
    assert owner.target_critic.value_scale_gamma==.99 and owner.target_critic.reference_transitions==839
    assert all(not p.requires_grad for p in owner.target_critic.parameters())


def test_scaling_uses_natural_horizon_without_future_failure_time():
    model=critic(); constant(model,1.)
    # A failure at the next physical step must not be smuggled in as T=1 or T=0.
    assert model(*inputs([793])).item()==pytest.approx(1-.99**46)
    assert model(*inputs([839])).item()==0


def test_config_migration_and_strict_resume_bind_output_parameterization():
    cfg=HOITrainConfig(); before=config_contract(cfg)
    cfg.stability.critic_horizon_scale=True
    with pytest.raises(ValueError,match='remaining-time'): cfg.validate()
    cfg.stability.enabled=True;cfg.stability.critic_remaining_time=True
    change=value_parameterization_change({'config':before},cfg)
    assert change['inherited_raw_parameters'] and not change['value_function_preserved']
    cfg.policy_trainer.gamma=1.
    with pytest.raises(ValueError,match='gamma'): cfg.validate()
    cfg.policy_trainer.gamma=.99
    enabled=config_contract(cfg)
    cfg.stability.critic_horizon_scale=False
    with pytest.raises(ValueError,match='Dropping'): value_parameterization_change({'config':enabled},cfg)
    # Restore rejects the config before it accesses model/native tensors.
    identity={'research_authority':research_authority()}
    owner=SimpleNamespace(cfg=cfg,identity=identity,buffer=SimpleNamespace(metadata={}))
    saved={'artifact_kind':'training state','schema':SCHEMA,'features':config_feature_schema(cfg),'identity':identity,'config':enabled,'lifecycle':cfg.execution,'replay_metadata':{}}
    with pytest.raises(ValueError,match='checkpoint config'): restore(owner,saved)


@pytest.mark.parametrize('kwargs',[{'remaining_time':False,'value_scale_gamma':.99,'reference_transitions':839},{'remaining_time':True,'value_scale_gamma':1.,'reference_transitions':839},{'remaining_time':True,'value_scale_gamma':.99,'reference_transitions':0},{'remaining_time':True,'reference_transitions':839}])
def test_invalid_constructor_rejects_ambiguous_value_definition(kwargs):
    with pytest.raises(ValueError): HOICritic(**kwargs)
