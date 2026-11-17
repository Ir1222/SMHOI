"""State-preserving experiments may not relax the physical/Replay contract."""

import copy
import pytest
import torch

from supermimic.hoi.experiment_fork import validate_fork_config
from supermimic.hoi.training_checkpoint import config_contract
from supermimic.hoi.training_config import HOITrainConfig
from supermimic.hoi.stability_config import StabilityCfg,actor_update_lr_factor


def test_named_learning_changes_are_allowed_but_world_count_is_fixed():
    cfg=HOITrainConfig(); source=config_contract(cfg)
    cfg.stability.enabled=True; cfg.stability.critic_loss='huber'
    cfg.coverage.full_start_ratio=.3; cfg.physical_critic.weight=.25
    cfg.policy_trainer.lr=5e-5; cfg.policy_trainer.critic_lr=1e-4
    validate_fork_config(source,config_contract(cfg))
    cfg.env.num_envs+=1
    with pytest.raises(ValueError,match='fixed configuration: env'):
        validate_fork_config(source,config_contract(cfg))


@pytest.mark.parametrize('group,key,value',[
    ('policy_trainer','gamma',.95),('policy_trainer','horizon',24),
    ('wm_trainer','batch_size',7),('schedule','updates_per_env_step',.8)])
def test_changed_learning_semantics_are_not_silently_imported(group,key,value):
    source=config_contract(HOITrainConfig()); target=copy.deepcopy(source)
    target[group][key]=value
    with pytest.raises(ValueError,match='fixed learning contract'):
        validate_fork_config(source,target)


def test_decay_progress_counts_only_new_updates_after_fork():
    cfg=StabilityCfg(enabled=True,actor_update_offset=1784,actor_decay_updates=8000)
    assert actor_update_lr_factor(cfg,1784-cfg.actor_update_offset)==1
    assert actor_update_lr_factor(cfg,9784-cfg.actor_update_offset)==pytest.approx(.1)


def test_coverage_fork_preserves_frames_of_already_recorded_episode_rewards():
    from supermimic.hoi.experiment_fork import reconstruct_reached_frames
    source={'frame':torch.tensor([20,820,0]),'ep_len':torch.tensor([20,5,0])}
    reached=reconstruct_reached_frames(source,torch.zeros(3,840,dtype=torch.long))
    assert reached[0,:20].tolist()==list(range(1,21))
    assert reached[1,:5].tolist()==[816,817,818,819,820]
    assert not reached[1,5:].any() and not reached[2].any()
    source['frame'][0]=19
    with pytest.raises(ValueError,match='episode counters'):
        reconstruct_reached_frames(source,torch.zeros_like(reached))


def test_discount_experiment_preserves_sampler_returns_and_normalization():
    cfg = HOITrainConfig()
    source = config_contract(cfg)
    old_bound = cfg.effective_sampler_g_max
    cfg.stability.enabled = True
    cfg.stability.policy_discount_experiment = True
    cfg.sampler_gamma = cfg.effective_sampler_gamma
    cfg.policy_trainer.gamma = .999
    change = validate_fork_config(source, config_contract(cfg))
    assert change['source_gamma'] == .99 and change['target_gamma'] == .999
    assert cfg.effective_sampler_gamma == .99
    assert cfg.effective_sampler_g_max == old_bound
    cfg.sampler_gamma = None
    with pytest.raises(ValueError, match='effective sampler discount'):
        validate_fork_config(source, config_contract(cfg))


@pytest.mark.parametrize('group,key,value', [
    ('physical_critic', 'weight', .25), ('stability', 'critic_horizon_scale', True)])
def test_discount_migration_rejects_incompatible_value_semantics(group, key, value):
    source = config_contract(HOITrainConfig())
    target = copy.deepcopy(source)
    target['stability'].update(enabled=True, policy_discount_experiment=True)
    target['sampler_gamma'] = .99
    target['policy_trainer']['gamma'] = .999
    target[group][key] = value
    with pytest.raises(ValueError, match='Discount migration'):
        validate_fork_config(source, target)


def test_discount_migration_does_not_reuse_old_cached_mc_targets():
    from supermimic.hoi.experiment_fork import validate_discount_cache
    validate_discount_cache({'runtime': {}})
    validate_discount_cache({'runtime': {'physical_value_cache': {'count': torch.tensor(0)}}})
    with pytest.raises(ValueError, match='old-discount MC targets'):
        validate_discount_cache({'runtime': {'physical_value_cache': {'count': torch.tensor(1)}}})
