"""Measured return boundaries, data isolation, age limits and resumable cache."""

from types import SimpleNamespace
import pytest
import torch

from supermimic.hoi.physical_critic import (PhysicalCriticCfg,PhysicalValueCache,
    observed_returns,ingest_training_episodes,validate_cache_checkpoint,physical_auxiliary_loss)
from supermimic.hoi.training_checkpoint import tensor_attributes
from supermimic.hoi.stability_config import StabilityCfg


def test_measured_return_handles_real_failure_and_natural_end_but_not_timeout():
    r=torch.tensor([1.,2.,3.],dtype=torch.float64)
    for terminal in ('clip_end','robot_failure','robot_failure+clip_end'):
        torch.testing.assert_close(observed_returns(r,.9,terminal),torch.tensor([5.23,4.7,3.],dtype=torch.float64))
    with pytest.raises(ValueError,match='absorbing'):
        observed_returns(r,.9,'timeout')


def test_validation_data_is_rejected_before_any_ingestion():
    with pytest.raises(ValueError,match='Validation/test'):
        ingest_training_episodes(None,{'dataset_role':'evaluation'}, {'dataset_role':'evaluation'},'x',1)


@pytest.mark.parametrize('maximum_age',[50,250])
def test_cache_age_and_future_policy_are_enforced(maximum_age):
    cfg=PhysicalCriticCfg(max_age_updates=maximum_age); cache=PhysicalValueCache(cfg,839,'cpu')
    assert cache.sample(0) is None
    cache.count.fill_(10); cache.actor_update.fill_(5)
    assert cache.sample(5+maximum_age) is not None
    assert cache.sample(6+maximum_age) is None
    with pytest.raises(ValueError,match='future'):
        cache.sample(4)


def test_checkpoint_metadata_binds_cache_to_physical_training_episode():
    cache=PhysicalValueCache(PhysicalCriticCfg(),839,'cpu')
    validate_cache_checkpoint(tensor_attributes(cache),None,1,'ref')
    cache.count.fill_(10); cache.actor_update.fill_(5); cache.physical_steps.fill_(10)
    provenance={'source_checkpoint_sha256':'00'*32,'actor_updates':5,'samples':10,
                'reference_sha256':'ref','dataset_role':'critic_training'}
    validate_cache_checkpoint(tensor_attributes(cache),provenance,5,'ref')
    with pytest.raises(ValueError,match='future'):
        validate_cache_checkpoint(tensor_attributes(cache),provenance,4,'ref')
    with pytest.raises(ValueError,match='provenance'):
        validate_cache_checkpoint(tensor_attributes(cache),dict(provenance,dataset_role='evaluation'),5,'ref')


def test_auxiliary_loss_has_critic_gradient_but_no_cached_feature_gradient():
    cache=PhysicalValueCache(PhysicalCriticCfg(),839,'cpu')
    cache.count.fill_(10); cache.actor_update.fill_(1); cache.targets[:10]=2.
    bias=torch.nn.Parameter(torch.tensor(0.))
    owner=SimpleNamespace(physical_value_cache=cache,learning_safety=SimpleNamespace(steps={'actor':1}))
    trainer=SimpleNamespace(stability_owner=owner,stability=StabilityCfg(enabled=True,critic_loss='huber'),
                            critic=lambda *xs:bias.expand(xs[0].shape[0]))
    loss=physical_auxiliary_loss(trainer); loss.backward()
    assert bias.grad.item()==pytest.approx(-1.)
    assert cache.features.grad is None


def test_collector_timeout_preserves_the_complete_training_boundary(tmp_path,monkeypatch):
    import subprocess
    from supermimic.hoi.physical_critic import collect_if_due
    from supermimic.hoi import training_checkpoint
    cache=PhysicalValueCache(PhysicalCriticCfg(),839,'cpu'); saves=[]
    owner=SimpleNamespace(physical_value_cache=cache,log_dir=tmp_path,
        learning_safety=SimpleNamespace(steps={'actor':1}),
        cfg=SimpleNamespace(seed=0,stability=StabilityCfg()),save=lambda:saves.append(True))
    monkeypatch.setattr(training_checkpoint,'save_evaluation_weights',lambda *args:None)
    def timeout(*args,**kwargs):
        raise subprocess.TimeoutExpired(args[0],kwargs['timeout'])
    monkeypatch.setattr(subprocess,'run',timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        collect_if_due(owner)
    assert saves==[True]
    assert int(cache.count)==0


@pytest.mark.parametrize('step,source,due',[(1784,None,False),(1785,None,True),(1833,1785,False),(1834,1785,True),(1835,1834,False),(1884,1834,True),(1886,1834,True)])
def test_fresh_collection_schedule_counts_new_actor_updates_after_fork(tmp_path,monkeypatch,step,source,due):
    from supermimic.hoi.physical_critic import collect_if_due
    from supermimic.hoi import training_checkpoint
    import subprocess
    cfg=PhysicalCriticCfg(collect_interval=50,max_age_updates=50)
    cache=PhysicalValueCache(cfg,839,'cpu');saves=[];calls=[]
    if source is not None:cache.count.fill_(10);cache.actor_update.fill_(source)
    owner=SimpleNamespace(physical_value_cache=cache,log_dir=tmp_path,
        learning_safety=SimpleNamespace(steps={'actor':step}),
        cfg=SimpleNamespace(seed=0,stability=StabilityCfg(actor_update_offset=1784)),save=lambda:saves.append(True))
    monkeypatch.setattr(training_checkpoint,'save_evaluation_weights',lambda *args:None)
    def observed(command,**kwargs):
        calls.append(command)
        raise RuntimeError('observed collection boundary')
    monkeypatch.setattr(subprocess,'run',observed)
    if due:
        with pytest.raises(RuntimeError,match='observed collection'):collect_if_due(owner)
        assert saves==[True] and len(calls)==1
        assert calls[0][-1]=='critic_training'
    else:
        collect_if_due(owner);assert not calls and not saves
    assert owner.learning_safety.steps=={'actor':step}
